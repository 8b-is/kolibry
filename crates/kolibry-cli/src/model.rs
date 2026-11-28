use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::os::unix::fs::FileExt;
use std::path::Path;

use kolibry_asm::ternary_2bit_gemv;
use kolibry_core::{
    Q16_ONE, Trit, pack_mlx_ternary_row, quantize_weights_ternary_absmean_q16, ratio::splitmix64,
};
use kolibry_gguf::{GgufError, ReadAt, inspect_safetensors_header};

#[cfg(target_os = "macos")]
use kolibry_gpu::metal::{MetalLayerWeights, MetalModelConfig};

use crate::pool::RowThreadPool;

pub struct PosixFileReader {
    file: File,
    len: u64,
}

impl PosixFileReader {
    pub fn open(path: &Path) -> std::io::Result<Self> {
        let file = File::open(path)?;
        let len = file.metadata()?.len();
        Ok(Self { file, len })
    }
}

impl ReadAt for PosixFileReader {
    fn file_len(&self) -> u64 {
        self.len
    }

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> Result<(), GgufError> {
        if offset.saturating_add(dst.len() as u64) > self.len {
            return Err(GgufError::OutOfBounds);
        }
        self.file
            .read_exact_at(dst, offset)
            .map_err(|_| GgufError::OutOfBounds)
    }
}

pub struct TernaryMatrix {
    pub rows: usize,
    pub cols: usize,
    pub scale: f32,
    pub packed: Vec<u8>,
}

const VALID_TERNARY_BYTE_LUT: [u8; 256] = {
    let mut lut = [0u8; 256];
    let mut i = 0usize;
    while i < 256 {
        let b0 = (i & 3) % 3;
        let b1 = ((i >> 2) & 3) % 3;
        let b2 = ((i >> 4) & 3) % 3;
        let b3 = ((i >> 6) & 3) % 3;
        lut[i] = (b0 | (b1 << 2) | (b2 << 4) | (b3 << 6)) as u8;
        i += 1;
    }
    lut
};

impl TernaryMatrix {
    pub fn from_f32(weights: &[f32], rows: usize, cols: usize) -> Self {
        assert_eq!(weights.len(), rows * cols);
        let q16: Vec<i32> = weights
            .iter()
            .map(|&v| {
                let s = (v * (Q16_ONE as f32)).clamp(-1.0e9, 1.0e9);
                s as i32
            })
            .collect();
        let mut trits = vec![Trit::Zero; weights.len()];
        let alpha_ratio = quantize_weights_ternary_absmean_q16(&q16, &mut trits);
        let scale = (alpha_ratio.to_q16() as f32) / (Q16_ONE as f32);

        let row_bytes = cols.div_ceil(4);
        let mut packed = vec![0u8; rows * row_bytes];
        for r in 0..rows {
            pack_mlx_ternary_row(
                &trits[r * cols..(r + 1) * cols],
                &mut packed[r * row_bytes..(r + 1) * row_bytes],
            );
        }
        Self {
            rows,
            cols,
            scale: if scale == 0.0 { 1.0 / 64.0 } else { scale },
            packed,
        }
    }

    pub fn synthetic(rows: usize, cols: usize, scale: f32, seed: u64) -> Self {
        let row_bytes = cols.div_ceil(4);
        let total_bytes = rows * row_bytes;
        let mut packed = vec![0u8; total_bytes];
        let mut s = splitmix64(seed ^ ((rows as u64) << 32) ^ (cols as u64));

        let chunks = total_bytes / 8;
        let ptr = packed.as_mut_ptr().cast::<u64>();
        for c in 0..chunks {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = (s ^ (s >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z ^= z >> 27;
            let bytes = z.to_le_bytes();
            let valid = [
                VALID_TERNARY_BYTE_LUT[bytes[0] as usize],
                VALID_TERNARY_BYTE_LUT[bytes[1] as usize],
                VALID_TERNARY_BYTE_LUT[bytes[2] as usize],
                VALID_TERNARY_BYTE_LUT[bytes[3] as usize],
                VALID_TERNARY_BYTE_LUT[bytes[4] as usize],
                VALID_TERNARY_BYTE_LUT[bytes[5] as usize],
                VALID_TERNARY_BYTE_LUT[bytes[6] as usize],
                VALID_TERNARY_BYTE_LUT[bytes[7] as usize],
            ];
            unsafe { ptr.add(c).write_unaligned(u64::from_le_bytes(valid)) };
        }
        for byte in &mut packed[chunks * 8..] {
            s = splitmix64(s);
            *byte = VALID_TERNARY_BYTE_LUT[(s & 0xFF) as usize];
        }

        Self {
            rows,
            cols,
            scale,
            packed,
        }
    }

    pub fn weight_count(&self) -> usize {
        self.rows * self.cols
    }

    pub fn packed_bytes(&self) -> usize {
        self.packed.len()
    }
}

pub struct TransformerLayer {
    pub attn_norm: Vec<f32>,
    pub attn_sub_ln: Option<Vec<f32>>,
    pub ffn_norm: Vec<f32>,
    pub ffn_sub_ln: Option<Vec<f32>>,
    pub wq: TernaryMatrix,
    pub wk: TernaryMatrix,
    pub wv: TernaryMatrix,
    pub wo: TernaryMatrix,
    pub w_gate: Option<TernaryMatrix>,
    pub w_up: TernaryMatrix,
    pub w_down: TernaryMatrix,
}

#[derive(Copy, Clone, Debug)]
pub struct ModelConfig {
    pub n_layers: usize,
    pub dim: usize,
    pub hidden_dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub max_seq: usize,
    pub rope_theta: f32,
    pub rms_eps: f32,
    pub rope_neox: bool,
}

pub struct KolibryModel {
    pub name: String,
    pub cfg: ModelConfig,
    pub token_emb: Vec<f32>,
    pub norm_out: Vec<f32>,
    pub lm_head: TernaryMatrix,
    pub layers: Vec<TransformerLayer>,
}

impl KolibryModel {
    pub fn total_ternary_weights(&self) -> usize {
        let mut total = self.lm_head.weight_count();
        for l in &self.layers {
            total += l.wq.weight_count()
                + l.wk.weight_count()
                + l.wv.weight_count()
                + l.wo.weight_count()
                + l.w_up.weight_count()
                + l.w_down.weight_count();
            if let Some(g) = &l.w_gate {
                total += g.weight_count();
            }
        }
        total
    }

    pub fn total_packed_bytes(&self) -> usize {
        let mut total = self.lm_head.packed_bytes();
        for l in &self.layers {
            total += l.wq.packed_bytes()
                + l.wk.packed_bytes()
                + l.wv.packed_bytes()
                + l.wo.packed_bytes()
                + l.w_up.packed_bytes()
                + l.w_down.packed_bytes();
            if let Some(g) = &l.w_gate {
                total += g.packed_bytes();
            }
        }
        total
    }

    pub fn synthetic(name: &str, cfg: ModelConfig, seed: u64) -> Self {
        let mut token_emb = vec![0.0f32; cfg.vocab_size * cfg.dim];
        for (i, v) in token_emb.iter_mut().enumerate() {
            let bits = splitmix64(seed ^ (i as u64));
            *v = ((bits & 0xFFFF) as f32 / 65535.0 - 0.5) * 0.1;
        }
        let norm_out = vec![1.0f32; cfg.dim];
        let lm_head = TernaryMatrix::synthetic(cfg.vocab_size, cfg.dim, 0.04, seed + 1);

        let q_dim = cfg.n_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            let base = seed + ((l as u64 + 1) * 100);
            layers.push(TransformerLayer {
                attn_norm: vec![1.0f32; cfg.dim],
                attn_sub_ln: None,
                ffn_norm: vec![1.0f32; cfg.dim],
                ffn_sub_ln: None,
                wq: TernaryMatrix::synthetic(q_dim, cfg.dim, 0.04, base + 1),
                wk: TernaryMatrix::synthetic(kv_dim, cfg.dim, 0.04, base + 2),
                wv: TernaryMatrix::synthetic(kv_dim, cfg.dim, 0.04, base + 3),
                wo: TernaryMatrix::synthetic(cfg.dim, q_dim, 0.04, base + 4),
                w_gate: Some(TernaryMatrix::synthetic(cfg.hidden_dim, cfg.dim, 0.04, base + 5)),
                w_up: TernaryMatrix::synthetic(cfg.hidden_dim, cfg.dim, 0.04, base + 6),
                w_down: TernaryMatrix::synthetic(cfg.dim, cfg.hidden_dim, 0.04, base + 7),
            });
        }

        Self {
            name: name.to_string(),
            cfg,
            token_emb,
            norm_out,
            lm_head,
            layers,
        }
    }

    #[cfg(target_os = "macos")]
    pub fn as_metal_config_and_layers(&self) -> (MetalModelConfig, Vec<MetalLayerWeights<'_>>) {
        self.as_metal_config_and_layers_steered(None, &[], 0.0)
    }

    #[cfg(target_os = "macos")]
    pub fn as_metal_config_and_layers_steered<'a>(
        &'a self,
        steer_layer: Option<usize>,
        steer_vec: &'a [f32],
        steer_alpha: f32,
    ) -> (MetalModelConfig, Vec<MetalLayerWeights<'a>>) {
        let mcfg = MetalModelConfig {
            n_layers: self.cfg.n_layers as u32,
            dim: self.cfg.dim as u32,
            hidden_dim: self.cfg.hidden_dim as u32,
            n_heads: self.cfg.n_heads as u32,
            n_kv_heads: self.cfg.n_kv_heads as u32,
            head_dim: self.cfg.head_dim as u32,
            vocab_size: self.cfg.vocab_size as u32,
            max_seq: self.cfg.max_seq as u32,
            rope_theta: self.cfg.rope_theta,
            rms_eps: self.cfg.rms_eps,
            rope_neox: u32::from(self.cfg.rope_neox),
        };
        let mut layers = Vec::with_capacity(self.layers.len());
        for (l_idx, l) in self.layers.iter().enumerate() {
            let wg = l
                .w_gate
                .as_ref()
                .expect("Metal resident SwiGLU requires gate projection");
            let apply_steer = steer_layer == Some(l_idx) && !steer_vec.is_empty();
            layers.push(MetalLayerWeights {
                attn_norm_f32: &l.attn_norm,
                ffn_norm_f32: &l.ffn_norm,
                wq_packed: &l.wq.packed,
                wq_scale: l.wq.scale,
                wk_packed: &l.wk.packed,
                wk_scale: l.wk.scale,
                wv_packed: &l.wv.packed,
                wv_scale: l.wv.scale,
                wo_packed: &l.wo.packed,
                wo_scale: l.wo.scale,
                w_gate_packed: &wg.packed,
                w_gate_scale: wg.scale,
                w_up_packed: &l.w_up.packed,
                w_up_scale: l.w_up.scale,
                w_down_packed: &l.w_down.packed,
                w_down_scale: l.w_down.scale,
                steer_vec_f32: apply_steer.then_some(steer_vec),
                steer_alpha: if apply_steer { steer_alpha } else { 0.0 },
            });
        }
        (mcfg, layers)
    }
}

pub struct CpuScratch {
    x: Vec<f32>,
    xn: Vec<f32>,
    x_i8: Vec<i8>,
    y_i32: Vec<i32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    att: Vec<f32>,
    hb: Vec<f32>,
    hb2: Vec<f32>,
    logits: Vec<f32>,
    k_cache: Vec<Vec<f32>>,
    v_cache: Vec<Vec<f32>>,
    scores: Vec<f32>,
}

impl CpuScratch {
    pub fn new(cfg: &ModelConfig) -> Self {
        let q_dim = cfg.n_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let max_y = q_dim
            .max(cfg.dim)
            .max(cfg.hidden_dim)
            .max(cfg.vocab_size);
        let max_x = cfg.dim.max(q_dim).max(cfg.hidden_dim);
        let kv_cache_elems = kv_dim * cfg.max_seq;
        Self {
            x: vec![0.0f32; cfg.dim],
            xn: vec![0.0f32; max_x],
            x_i8: vec![0i8; max_x],
            y_i32: vec![0i32; max_y],
            q: vec![0.0f32; q_dim],
            k: vec![0.0f32; kv_dim],
            v: vec![0.0f32; kv_dim],
            att: vec![0.0f32; q_dim],
            hb: vec![0.0f32; cfg.hidden_dim],
            hb2: vec![0.0f32; cfg.hidden_dim],
            logits: vec![0.0f32; cfg.vocab_size],
            k_cache: (0..cfg.n_layers)
                .map(|_| vec![0.0f32; kv_cache_elems])
                .collect(),
            v_cache: (0..cfg.n_layers)
                .map(|_| vec![0.0f32; kv_cache_elems])
                .collect(),
            scores: vec![0.0f32; cfg.max_seq],
        }
    }
}

#[inline]
fn rmsnorm(out: &mut [f32], x: &[f32], w: &[f32], eps: f32) {
    let n = x.len();
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let inv = 1.0f32 / (ss / (n as f32) + eps).sqrt();
    for i in 0..n {
        out[i] = x[i] * inv * w[i];
    }
}

#[inline]
fn quantize_act_i8(x: &[f32], x_i8: &mut [i8]) -> f32 {
    let mut max_abs = 0.0f32;
    for &v in x {
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs < 1e-8 {
        x_i8[..x.len()].fill(0);
        return 0.0;
    }
    let inv = 127.0f32 / max_abs;
    for (dst, &src) in x_i8[..x.len()].iter_mut().zip(x.iter()) {
        *dst = (src * inv).round().clamp(-127.0, 127.0) as i8;
    }
    max_abs / 127.0f32
}

fn ternary_linear(
    pool: &RowThreadPool,
    w: &TernaryMatrix,
    x_f32: &[f32],
    x_i8: &mut [i8],
    y_i32: &mut [i32],
    out_f32: &mut [f32],
    add_residual: bool,
) {
    let x_scale = quantize_act_i8(&x_f32[..w.cols], &mut x_i8[..w.cols]);
    let row_bytes = w.cols.div_ceil(4);
    let cols = w.cols;
    let packed = &w.packed;
    let xq = &x_i8[..cols];

    if w.rows * w.cols >= 16_777_216 && pool.thread_count() > 1 {
        let y_base = y_i32.as_mut_ptr() as usize;
        pool.parallel_rows(w.rows, &|r0, r1| {
            let len = r1 - r0;
            let y_slice = unsafe {
                core::slice::from_raw_parts_mut((y_base as *mut i32).add(r0), len)
            };
            ternary_2bit_gemv(
                &packed[r0 * row_bytes..r1 * row_bytes],
                xq,
                y_slice,
                len,
                cols,
            );
        });
    } else {
        ternary_2bit_gemv(packed, xq, &mut y_i32[..w.rows], w.rows, cols);
    }

    let combined = w.scale * x_scale;
    if add_residual {
        for r in 0..w.rows {
            out_f32[r] += (y_i32[r] as f32) * combined;
        }
    } else {
        for r in 0..w.rows {
            out_f32[r] = (y_i32[r] as f32) * combined;
        }
    }
}

pub fn forward_cpu_token(
    model: &KolibryModel,
    pool: &RowThreadPool,
    sc: &mut CpuScratch,
    token_id: usize,
    pos: usize,
) -> usize {
    let cfg = &model.cfg;
    let dim = cfg.dim;
    let q_dim = cfg.n_heads * cfg.head_dim;
    let kv_dim = cfg.n_kv_heads * cfg.head_dim;
    let hd = cfg.head_dim;
    let kv_mul = cfg.n_heads / cfg.n_kv_heads;
    let inv_sqrt_hd = 1.0f32 / (hd as f32).sqrt();

    let emb_off = token_id * dim;
    sc.x.copy_from_slice(&model.token_emb[emb_off..emb_off + dim]);

    for (l_idx, layer) in model.layers.iter().enumerate() {
        rmsnorm(&mut sc.xn[..dim], &sc.x, &layer.attn_norm, cfg.rms_eps);
        ternary_linear(pool, &layer.wq, &sc.xn, &mut sc.x_i8, &mut sc.y_i32, &mut sc.q, false);
        ternary_linear(pool, &layer.wk, &sc.xn, &mut sc.x_i8, &mut sc.y_i32, &mut sc.k, false);
        ternary_linear(pool, &layer.wv, &sc.xn, &mut sc.x_i8, &mut sc.y_i32, &mut sc.v, false);

        // RoPE on Q & K
        let half_hd = hd / 2;
        for i in 0..half_hd {
            let freq = cfg.rope_theta.powf(-((i * 2) as f32) / (hd as f32));
            let angle = (pos as f32) * freq;
            let (s, c) = angle.sin_cos();
            for h in 0..cfg.n_heads {
                let base = h * hd;
                let (i0, i1) = if cfg.rope_neox {
                    (base + i, base + i + half_hd)
                } else {
                    (base + i * 2, base + i * 2 + 1)
                };
                let q0 = sc.q[i0];
                let q1 = sc.q[i1];
                sc.q[i0] = q0 * c - q1 * s;
                sc.q[i1] = q0 * s + q1 * c;
            }
            for kvh in 0..cfg.n_kv_heads {
                let base = kvh * hd;
                let (i0, i1) = if cfg.rope_neox {
                    (base + i, base + i + half_hd)
                } else {
                    (base + i * 2, base + i * 2 + 1)
                };
                let k0 = sc.k[i0];
                let k1 = sc.k[i1];
                sc.k[i0] = k0 * c - k1 * s;
                sc.k[i1] = k0 * s + k1 * c;
            }
        }

        // Write KV cache [kvh][pos][hd]
        let kc = &mut sc.k_cache[l_idx];
        let vc = &mut sc.v_cache[l_idx];
        for kvh in 0..cfg.n_kv_heads {
            let off = (kvh * cfg.max_seq + pos) * hd;
            let src_off = kvh * hd;
            kc[off..off + hd].copy_from_slice(&sc.k[src_off..src_off + hd]);
            vc[off..off + hd].copy_from_slice(&sc.v[src_off..src_off + hd]);
        }

        // GQA attention
        for h in 0..cfg.n_heads {
            let kvh = h / kv_mul;
            let kv_base = kvh * cfg.max_seq * hd;
            let qh = &sc.q[h * hd..(h + 1) * hd];
            let mut max_s = f32::NEG_INFINITY;
            for (t, score_slot) in sc.scores[..=pos].iter_mut().enumerate() {
                let off = kv_base + t * hd;
                let kt = &kc[off..off + hd];
                let mut dot = 0.0f32;
                for d in 0..hd {
                    dot += qh[d] * kt[d];
                }
                let score = dot * inv_sqrt_hd;
                *score_slot = score;
                if score > max_s {
                    max_s = score;
                }
            }
            let mut sum_exp = 0.0f32;
            for score_slot in &mut sc.scores[..=pos] {
                let w = (*score_slot - max_s).exp();
                *score_slot = w;
                sum_exp += w;
            }
            let inv = 1.0f32 / sum_exp;
            let out_h = &mut sc.att[h * hd..(h + 1) * hd];
            out_h.fill(0.0);
            for (t, &score_w) in sc.scores[..=pos].iter().enumerate() {
                let w = score_w * inv;
                let off = kv_base + t * hd;
                let vt = &vc[off..off + hd];
                for d in 0..hd {
                    out_h[d] += w * vt[d];
                }
            }
        }

        let att_in = if let Some(sub_ln) = &layer.attn_sub_ln {
            rmsnorm(&mut sc.xn[..q_dim], &sc.att[..q_dim], sub_ln, cfg.rms_eps);
            &sc.xn[..q_dim]
        } else {
            &sc.att[..q_dim]
        };
        ternary_linear(pool, &layer.wo, att_in, &mut sc.x_i8, &mut sc.y_i32, &mut sc.x, true);

        // FFN
        rmsnorm(&mut sc.xn[..dim], &sc.x, &layer.ffn_norm, cfg.rms_eps);
        ternary_linear(pool, &layer.w_up, &sc.xn, &mut sc.x_i8, &mut sc.y_i32, &mut sc.hb, false);
        if let Some(w_gate) = &layer.w_gate {
            ternary_linear(pool, w_gate, &sc.xn, &mut sc.x_i8, &mut sc.y_i32, &mut sc.hb2, false);
            for i in 0..cfg.hidden_dim {
                let g = sc.hb2[i];
                let silu = g / (1.0f32 + (-g).exp());
                sc.hb[i] *= silu;
            }
        } else {
            // Non-gated BitNet ReLU^2 activation
            for v in &mut sc.hb[..cfg.hidden_dim] {
                let r = (*v).max(0.0);
                *v = r * r;
            }
        }

        let ffn_in = if let Some(sub_ln) = &layer.ffn_sub_ln {
            rmsnorm(&mut sc.xn[..cfg.hidden_dim], &sc.hb[..cfg.hidden_dim], sub_ln, cfg.rms_eps);
            &sc.xn[..cfg.hidden_dim]
        } else {
            &sc.hb[..cfg.hidden_dim]
        };
        ternary_linear(pool, &layer.w_down, ffn_in, &mut sc.x_i8, &mut sc.y_i32, &mut sc.x, true);
    }

    rmsnorm(&mut sc.xn[..dim], &sc.x, &model.norm_out, cfg.rms_eps);
    ternary_linear(pool, &model.lm_head, &sc.xn, &mut sc.x_i8, &mut sc.y_i32, &mut sc.logits, false);

    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in sc.logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    let _ = kv_dim;
    best_i
}

struct TensorEntry {
    shape: [u64; 4],
    ndim: u8,
    data_start: u64,
    data_end: u64,
}

fn read_f32_tensor(file: &File, data_base: u64, entry: &TensorEntry) -> std::io::Result<Vec<f32>> {
    let bytes_len = (entry.data_end - entry.data_start) as usize;
    let mut raw = vec![0u8; bytes_len];
    file.read_exact_at(&mut raw, data_base + entry.data_start)?;
    let n = bytes_len / 4;
    let mut out = Vec::with_capacity(n);
    for &chunk in raw.as_chunks::<4>().0 {
        out.push(f32::from_le_bytes(chunk));
    }
    Ok(out)
}

pub fn load_safetensors_model(path: &Path) -> Result<KolibryModel, String> {
    let mut file = File::open(path).map_err(|e| format!("open failed: {e}"))?;
    let file_len = file
        .metadata()
        .map_err(|e| format!("metadata failed: {e}"))?
        .len();
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)
        .map_err(|e| format!("header len read failed: {e}"))?;
    let hdr_len = u64::from_le_bytes(len_buf);
    if hdr_len > 32 * 1024 * 1024 {
        return Err("SafeTensors header unexpectedly large".into());
    }
    let mut hdr = vec![0u8; hdr_len as usize];
    file.read_exact(&mut hdr)
        .map_err(|e| format!("header read failed: {e}"))?;
    let data_base = 8 + hdr_len;

    let mut map: BTreeMap<String, TensorEntry> = BTreeMap::new();
    let _summary = inspect_safetensors_header(&hdr, hdr_len, file_len, Some(|meta: &kolibry_gguf::SafetensorsTensorMeta| {
        let name = core::str::from_utf8(&hdr[meta.name_start..meta.name_start + meta.name_len])
            .unwrap_or_default()
            .to_string();
        map.insert(
            name,
            TensorEntry {
                shape: meta.shape,
                ndim: meta.rank as u8,
                data_start: meta.data_start,
                data_end: meta.data_end,
            },
        );
    }))
    .map_err(|e| format!("safetensors parse error: {e}"))?;

    let emb_entry = map.get("embed.weight").ok_or("missing embed.weight")?;
    if emb_entry.ndim < 2 {
        return Err("embed.weight must be 2D".into());
    }
    let vocab_size = emb_entry.shape[0] as usize;
    let dim = emb_entry.shape[1] as usize;

    let mut n_layers = 0usize;
    while map.contains_key(&format!("blocks.{n_layers}.attn_norm.weight")) {
        n_layers += 1;
    }
    if n_layers == 0 {
        return Err("no blocks.0.* layers found".into());
    }

    let up0 = map
        .get("blocks.0.ffn.up_proj.weight")
        .ok_or("missing blocks.0.ffn.up_proj.weight")?;
    let hidden_dim = up0.shape[0] as usize;
    let head_dim = 64usize;
    let n_heads = (dim / head_dim).max(1);

    let token_emb = read_f32_tensor(&file, data_base, emb_entry).map_err(|e| e.to_string())?;
    let norm_out = read_f32_tensor(
        &file,
        data_base,
        map.get("norm.weight").ok_or("missing norm.weight")?,
    )
    .map_err(|e| e.to_string())?;
    let lm_f32 = read_f32_tensor(
        &file,
        data_base,
        map.get("lm_head.weight").ok_or("missing lm_head.weight")?,
    )
    .map_err(|e| e.to_string())?;
    let lm_head = TernaryMatrix::from_f32(&lm_f32, vocab_size, dim);

    let mut layers = Vec::with_capacity(n_layers);
    for l in 0..n_layers {
        let pfx = format!("blocks.{l}");
        let get = |s: &str| map.get(s).ok_or_else(|| format!("missing tensor {s}"));
        let load = |name: &str| -> Result<Vec<f32>, String> {
            let e = get(name)?;
            read_f32_tensor(&file, data_base, e).map_err(|err| err.to_string())
        };
        let load_opt = |name: &str| -> Result<Option<Vec<f32>>, String> {
            match map.get(name) {
                Some(e) => read_f32_tensor(&file, data_base, e)
                    .map(Some)
                    .map_err(|err| err.to_string()),
                None => Ok(None),
            }
        };

        let attn_norm = load(&format!("{pfx}.attn_norm.weight"))?;
        let ffn_norm = load(&format!("{pfx}.ffn_norm.weight"))?;
        let attn_sub_ln = load_opt(&format!("{pfx}.attn.sub_ln.weight"))?;
        let ffn_sub_ln = load_opt(&format!("{pfx}.ffn.sub_ln.weight"))?;

        let wq = TernaryMatrix::from_f32(&load(&format!("{pfx}.attn.q_proj.weight"))?, dim, dim);
        let wk = TernaryMatrix::from_f32(&load(&format!("{pfx}.attn.k_proj.weight"))?, dim, dim);
        let wv = TernaryMatrix::from_f32(&load(&format!("{pfx}.attn.v_proj.weight"))?, dim, dim);
        let wo = TernaryMatrix::from_f32(&load(&format!("{pfx}.attn.o_proj.weight"))?, dim, dim);
        let w_up =
            TernaryMatrix::from_f32(&load(&format!("{pfx}.ffn.up_proj.weight"))?, hidden_dim, dim);
        let w_down =
            TernaryMatrix::from_f32(&load(&format!("{pfx}.ffn.down_proj.weight"))?, dim, hidden_dim);
        let w_gate = load_opt(&format!("{pfx}.ffn.gate_proj.weight"))?
            .map(|gf| TernaryMatrix::from_f32(&gf, hidden_dim, dim));

        layers.push(TransformerLayer {
            attn_norm,
            attn_sub_ln,
            ffn_norm,
            ffn_sub_ln,
            wq,
            wk,
            wv,
            wo,
            w_gate,
            w_up,
            w_down,
        });
    }

    let emb_len = token_emb.len();
    let _ = emb_len;

    Ok(KolibryModel {
        name: path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("safetensors")
            .to_string(),
        cfg: ModelConfig {
            n_layers,
            dim,
            hidden_dim,
            n_heads,
            n_kv_heads: n_heads,
            head_dim,
            vocab_size,
            max_seq: 1024,
            rope_theta: 10000.0,
            rms_eps: 1e-5,
            rope_neox: false,
        },
        token_emb,
        norm_out,
        lm_head,
        layers,
    })
}
