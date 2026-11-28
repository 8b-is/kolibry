use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::process::Command;

use kolibry_core::{
    OSPOP_A6P_OPTIMAL_LEVEL, OSPOP_TRITS_PER_BYTE, Q16_ONE, Trit, hadamard_block_rotate_i64,
    ospop_pack5_row, ospop_qdelta_quantize_q16, ospop_quantize_group_07_i64,
    ospop_trit_flip_stats,
};
use kolibry_gguf::inspect_safetensors_header;

pub const DEFAULT_LAYER14_PATH: &str =
    "/Users/peterlodri/Downloads/work-independent/ospop-grpo-lab/out/ospop_grpo_layer14.safetensors";
const OSPOP_BIN_PATH: &str = "/Users/peterlodri/.local/bin/ospop";
const Q30_SCALE: f64 = (1i64 << 30) as f64;
const GROUP_SIZE: usize = 128;

struct StEntry {
    shape: [u64; 4],
    rank: usize,
    data_start: u64,
    data_end: u64,
}

type F32TensorMap = BTreeMap<String, (Vec<u64>, Vec<f32>)>;

fn load_safetensors_f32_map(path: &Path) -> Result<F32TensorMap, String> {
    let mut file = File::open(path).map_err(|e| format!("open {} failed: {e}", path.display()))?;
    let file_len = file
        .metadata()
        .map_err(|e| format!("metadata failed: {e}"))?
        .len();
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)
        .map_err(|e| format!("read header len failed: {e}"))?;
    let hdr_len = u64::from_le_bytes(len_buf);
    if hdr_len > 32 * 1024 * 1024 {
        return Err("SafeTensors header unexpectedly large".into());
    }
    let mut hdr = vec![0u8; hdr_len as usize];
    file.read_exact(&mut hdr)
        .map_err(|e| format!("read header failed: {e}"))?;
    let data_base = 8 + hdr_len;

    let mut entries: BTreeMap<String, StEntry> = BTreeMap::new();
    let _summary = inspect_safetensors_header(
        &hdr,
        hdr_len,
        file_len,
        Some(|meta: &kolibry_gguf::SafetensorsTensorMeta| {
            let name = core::str::from_utf8(&hdr[meta.name_start..meta.name_start + meta.name_len])
                .unwrap_or_default()
                .to_string();
            entries.insert(
                name,
                StEntry {
                    shape: meta.shape,
                    rank: meta.rank,
                    data_start: meta.data_start,
                    data_end: meta.data_end,
                },
            );
        }),
    )
    .map_err(|e| format!("safetensors inspect failed: {e}"))?;

    let mut out = BTreeMap::new();
    for (name, e) in entries {
        let byte_len = (e.data_end - e.data_start) as usize;
        let mut raw = vec![0u8; byte_len];
        file.read_exact_at(&mut raw, data_base + e.data_start)
            .map_err(|err| format!("read tensor {name} failed: {err}"))?;
        let mut vals = Vec::with_capacity(byte_len / 4);
        for &chunk in raw.as_chunks::<4>().0 {
            vals.push(f32::from_le_bytes(chunk));
        }
        let shape = e.shape[..e.rank].to_vec();
        out.insert(name, (shape, vals));
    }
    Ok(out)
}

struct OspopAuditStats {
    trits: Vec<Trit>,
    scales: Vec<f64>,
    sparsity: f64,
    mse: f64,
    min_scale: f64,
    max_scale: f64,
    packed5_bytes: usize,
}

fn eval_ospop_07(vals: &[f32], group_size: usize) -> OspopAuditStats {
    let n = vals.len();
    let mut trits = vec![Trit::Zero; n];
    let mut scales = Vec::with_capacity(n.div_ceil(group_size));
    let mut sq_err = 0.0f64;
    let mut zeros = 0usize;
    let mut min_s = f64::INFINITY;
    let mut max_s = 0.0f64;

    for (chunk_idx, w_chunk) in vals.chunks(group_size).enumerate() {
        let q30: Vec<i64> = w_chunk
            .iter()
            .map(|&v| (f64::from(v) * Q30_SCALE).round() as i64)
            .collect();
        let off = chunk_idx * group_size;
        let t_slice = &mut trits[off..off + w_chunk.len()];
        let r = ospop_quantize_group_07_i64(&q30, t_slice);
        let scale = if r.q == 0 || r.p == 0 {
            0.0
        } else {
            (r.p as f64) / ((r.q as f64) * Q30_SCALE)
        };
        scales.push(scale);
        if scale > 0.0 {
            if scale < min_s {
                min_s = scale;
            }
            if scale > max_s {
                max_s = scale;
            }
        }
        for (&w, &t) in w_chunk.iter().zip(t_slice.iter()) {
            let tv = match t {
                Trit::Neg => -1.0,
                Trit::Zero => {
                    zeros += 1;
                    0.0
                }
                Trit::Pos => 1.0,
            };
            let diff = f64::from(w) - scale * tv;
            sq_err += diff * diff;
        }
    }

    let mut p5_buf = vec![0u8; n.div_ceil(OSPOP_TRITS_PER_BYTE)];
    let packed5_bytes = ospop_pack5_row(&trits, &mut p5_buf);

    OspopAuditStats {
        trits,
        scales,
        sparsity: (zeros as f64) / (n as f64),
        mse: sq_err / (n as f64),
        min_scale: if min_s.is_finite() { min_s } else { 0.0 },
        max_scale: max_s,
        packed5_bytes,
    }
}

fn eval_qdelta_l4(vals: &[f32], group_size: usize) -> Result<OspopAuditStats, String> {
    let n = vals.len();
    let mut trits = vec![Trit::Zero; n];
    let mut scales = Vec::with_capacity(n.div_ceil(group_size));
    let mut sq_err = 0.0f64;
    let mut zeros = 0usize;
    let mut min_s = f64::INFINITY;
    let mut max_s = 0.0f64;

    for (chunk_idx, w_chunk) in vals.chunks(group_size).enumerate() {
        let q16: Vec<i32> = w_chunk
            .iter()
            .map(|&v| {
                let s = (f64::from(v) * (Q16_ONE as f64)).round();
                s.clamp(i32::MIN as f64, i32::MAX as f64) as i32
            })
            .collect();
        let off = chunk_idx * group_size;
        let t_slice = &mut trits[off..off + w_chunk.len()];
        let r = ospop_qdelta_quantize_q16(&q16, OSPOP_A6P_OPTIMAL_LEVEL, t_slice)
            .map_err(|e| e.to_string())?;
        let scale = if r.q == 0 || r.p == 0 {
            0.0
        } else {
            (r.p as f64) / (r.q as f64)
        };
        scales.push(scale);
        if scale > 0.0 {
            if scale < min_s {
                min_s = scale;
            }
            if scale > max_s {
                max_s = scale;
            }
        }
        for (&w, &t) in w_chunk.iter().zip(t_slice.iter()) {
            let tv = match t {
                Trit::Neg => -1.0,
                Trit::Zero => {
                    zeros += 1;
                    0.0
                }
                Trit::Pos => 1.0,
            };
            let diff = f64::from(w) - scale * tv;
            sq_err += diff * diff;
        }
    }

    let mut p5_buf = vec![0u8; n.div_ceil(OSPOP_TRITS_PER_BYTE)];
    let packed5_bytes = ospop_pack5_row(&trits, &mut p5_buf);

    Ok(OspopAuditStats {
        trits,
        scales,
        sparsity: (zeros as f64) / (n as f64),
        mse: sq_err / (n as f64),
        min_scale: if min_s.is_finite() { min_s } else { 0.0 },
        max_scale: max_s,
        packed5_bytes,
    })
}

fn eval_hadamard_ptq(vals: &[f32], cols: usize, block_size: usize) -> Result<(f64, f64), String> {
    let mut rotated: Vec<i64> = vals
        .iter()
        .map(|&v| (f64::from(v) * Q30_SCALE).round() as i64)
        .collect();
    for row in rotated.chunks_exact_mut(cols) {
        hadamard_block_rotate_i64(row, block_size).map_err(|e| e.to_string())?;
    }

    let n = vals.len();
    let mut recon_q30 = vec![0i64; n];
    let mut zeros = 0usize;
    let mut trits = [Trit::Zero; GROUP_SIZE];
    for (g, r_chunk) in rotated.chunks(GROUP_SIZE).enumerate() {
        let r = ospop_quantize_group_07_i64(r_chunk, &mut trits[..r_chunk.len()]);
        let scale_q30 = if r.q == 0 || r.p == 0 {
            0i128
        } else {
            ((r.p as i128) + (r.q as i128 / 2)) / (r.q as i128)
        };
        let off = g * GROUP_SIZE;
        for (i, &t) in trits[..r_chunk.len()].iter().enumerate() {
            if t == Trit::Zero {
                zeros += 1;
            }
            recon_q30[off + i] = ((t as i8 as i128) * scale_q30) as i64;
        }
    }

    // Apply orthonormal inverse H_B (involution) to compare MSE in original weight space.
    for row in recon_q30.chunks_exact_mut(cols) {
        hadamard_block_rotate_i64(row, block_size).map_err(|e| e.to_string())?;
    }

    let mut sq_err = 0.0f64;
    for (&w, &rq) in vals.iter().zip(recon_q30.iter()) {
        let rw = (rq as f64) / Q30_SCALE;
        let diff = f64::from(w) - rw;
        sq_err += diff * diff;
    }
    Ok(((zeros as f64) / (n as f64), sq_err / (n as f64)))
}

fn extract_json_f64(json: &str, key: &str) -> Option<f64> {
    let needle = format!("\"{key}\":");
    let pos = json.find(&needle)?;
    let rest = json[pos + needle.len()..].trim_start();
    let end = rest
        .find([',', '}', '\n', '\r'])
        .unwrap_or(rest.len());
    rest[..end].trim().parse::<f64>().ok()
}

fn query_ospop_oracle(
    path: &Path,
    tensor: &str,
    scheme: &str,
    level: Option<usize>,
) -> Option<(f64, f64, f64, f64)> {
    if !Path::new(OSPOP_BIN_PATH).exists() {
        return None;
    }
    let mut cmd = Command::new(OSPOP_BIN_PATH);
    cmd.args([
        "--json",
        "--file",
        path.to_str()?,
        "quantize",
        "--tensor",
        tensor,
        "--group-size",
        "128",
        "--scheme",
        scheme,
    ]);
    if let Some(lvl) = level {
        cmd.args(["--level", &lvl.to_string()]);
    }
    let out = cmd.output().ok()?;
    if !out.status.success() {
        return None;
    }
    let txt = String::from_utf8_lossy(&out.stdout);
    Some((
        extract_json_f64(&txt, "sparsity")?,
        extract_json_f64(&txt, "mse")?,
        extract_json_f64(&txt, "min_scale")?,
        extract_json_f64(&txt, "max_scale")?,
    ))
}

pub fn cmd_ospop_audit(path: &Path) -> Result<(), String> {
    if !path.exists() {
        return Err(format!("Layer-14 SafeTensors checkpoint not found at {}", path.display()));
    }
    let map = load_safetensors_f32_map(path)?;
    println!("========================================================================");
    println!(" Kolibry x OmnispherePop (ospop) Weight-Programming Audit");
    println!("========================================================================");
    println!(" Checkpoint : {}", path.display());

    let tensor_names = [
        "layer14.o_proj.base",
        "layer14.o_proj.grpo",
        "layer14.o_proj.delta",
        "layer14.down_proj.base",
        "layer14.down_proj.grpo",
        "layer14.down_proj.delta",
    ];

    println!(
        "\n {:<24} {:<10} {:>8} {:>12} {:>22} {:>10}",
        "Tensor", "Scheme", "Sparsity", "MSE", "Scale [min, max]", "Pack5 B"
    );
    println!(" {}", "-".repeat(92));

    let mut parsed_trits: BTreeMap<&str, OspopAuditStats> = BTreeMap::new();
    for &tname in &tensor_names {
        let (_, vals) = map
            .get(tname)
            .ok_or_else(|| format!("missing tensor {tname}"))?;
        let st = eval_ospop_07(vals, GROUP_SIZE);
        println!(
            " {:<24} {:<10} {:>7.3}% {:>12.4e} [{:.5}, {:.5}] {:>10}",
            tname,
            "t-0.7/g128",
            st.sparsity * 100.0,
            st.mse,
            st.min_scale,
            st.max_scale,
            st.packed5_bytes
        );
        parsed_trits.insert(tname, st);
    }

    for &tname in &["layer14.o_proj.base", "layer14.down_proj.base"] {
        let (_, vals) = &map[tname];
        let qd = eval_qdelta_l4(vals, GROUP_SIZE)?;
        println!(
            " {:<24} {:<10} {:>7.3}% {:>12.4e} [{:.5}, {:.5}] {:>10}",
            tname,
            "qdelta-L4",
            qd.sparsity * 100.0,
            qd.mse,
            qd.min_scale,
            qd.max_scale,
            qd.packed5_bytes
        );
    }

    // Finding 2: Trit-flip anatomy
    println!("\n--- Finding 2: RLVR Trit-Flip Anatomy (o_proj vs down_proj) ---");
    for proj in ["o_proj", "down_proj"] {
        let bname = format!("layer14.{proj}.base");
        let gname = format!("layer14.{proj}.grpo");
        let flips = ospop_trit_flip_stats(
            &parsed_trits[bname.as_str()].trits,
            &parsed_trits[gname.as_str()].trits,
        );
        let pct = (flips.total_flips() as f64) * 100.0 / (flips.total as f64);
        println!(
            "  {:<10}: total={} flipped={} ({:.4}%) | 0->+-1: {} | +-1->0: {} | direct +1<->-1: {}",
            proj,
            flips.total,
            flips.total_flips(),
            pct,
            flips.zero_to_nonzero,
            flips.nonzero_to_zero,
            flips.direct_sign_flips
        );
    }

    // Finding 1: 1.58b Diff Overlay reconstruction fidelity (Base + ospop(ΔW) vs GRPO)
    println!("\n--- Finding 1: 1.58-bit ospop(DeltaW) Diff Overlay Fidelity ---");
    for proj in ["o_proj", "down_proj"] {
        let base_vals = &map[&format!("layer14.{proj}.base")].1;
        let grpo_vals = &map[&format!("layer14.{proj}.grpo")].1;
        let delta_st = &parsed_trits[format!("layer14.{proj}.delta").as_str()];
        let mut sq_err = 0.0f64;
        for (idx, (&b, &g)) in base_vals.iter().zip(grpo_vals.iter()).enumerate() {
            let tv = match delta_st.trits[idx] {
                Trit::Neg => -1.0,
                Trit::Zero => 0.0,
                Trit::Pos => 1.0,
            };
            let approx_g = f64::from(b) + delta_st.scales[idx / GROUP_SIZE] * tv;
            let err = approx_g - f64::from(g);
            sq_err += err * err;
        }
        println!(
            "  {:<10}: base + ospop(delta) vs FP32 GRPO MSE = {:.4e} ({} B packed5 = {:.1}% smaller than F32)",
            proj,
            sq_err / (grpo_vals.len() as f64),
            delta_st.packed5_bytes,
            (1.0 - (delta_st.packed5_bytes as f64) / ((grpo_vals.len() * 4) as f64)) * 100.0
        );
    }

    // Finding 4: Orthogonal Block Hadamard Pre-Rotation for 1.6-bpw PTQ
    println!("\n--- Finding 4: Orthogonal Integer Block Hadamard Pre-Rotation ---");
    for tname in ["layer14.o_proj.base", "layer14.down_proj.base"] {
        let (shape, vals) = &map[tname];
        let cols = (*shape.last().unwrap_or(&256)) as usize;
        let raw = &parsed_trits[tname];
        let (sp16, mse16) = eval_hadamard_ptq(vals, cols, 16)?;
        let (sp64, mse64) = eval_hadamard_ptq(vals, cols, 64)?;
        let (sp256, mse256) = eval_hadamard_ptq(vals, cols, 256)?;
        println!(
            "  {:<22}: Raw MSE {:.4e} ({:.2}% sp) | WHT-16 {:.4e} ({:.2}%) | WHT-64 {:.4e} ({:.2}%) | WHT-256 {:.4e} ({:.2}%)",
            tname,
            raw.mse,
            raw.sparsity * 100.0,
            mse16,
            sp16 * 100.0,
            mse64,
            sp64 * 100.0,
            mse256,
            sp256 * 100.0
        );
    }

    // Bit-exact cross-verification against installed `ospop` oracle binary
    println!("\n--- Live Oracle Parity vs /Users/peterlodri/.local/bin/ospop ---");
    for &(tname, scheme, level) in &[
        ("layer14.o_proj.base", "ternary", None),
        ("layer14.o_proj.delta", "ternary", None),
        ("layer14.o_proj.base", "qdelta", Some(OSPOP_A6P_OPTIMAL_LEVEL)),
    ] {
        let (_, vals) = &map[tname];
        let ours = match level {
            None => eval_ospop_07(vals, GROUP_SIZE),
            Some(_) => eval_qdelta_l4(vals, GROUP_SIZE)?,
        };
        if let Some((osp_sp, osp_mse, _, _)) = query_ospop_oracle(path, tname, scheme, level) {
            let sp_diff = (ours.sparsity - osp_sp).abs();
            let mse_rel = (ours.mse - osp_mse).abs() / osp_mse.max(1e-30);
            println!(
                "  {:<22} ({:<7}): kolibry sp={:.6} mse={:.6e} | ospop sp={:.6} mse={:.6e} | sp_diff={:.2e} mse_rel={:.2e}",
                tname, scheme, ours.sparsity, ours.mse, osp_sp, osp_mse, sp_diff, mse_rel
            );
        } else {
            println!("  {tname} ({scheme}): skipped live oracle check (ospop binary unavailable)");
        }
    }

    Ok(())
}
