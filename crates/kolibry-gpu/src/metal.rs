use core::ffi::{CStr, c_char, c_void};
use core::fmt;
use core::ptr::NonNull;

use kolibry_core::{BlockQ4K, X2_BLOCK_BYTES};

const KOLIBRY_METALLIB_BYTES: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/kolibry_metal.metallib"));

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct MetalModelConfig {
    pub n_layers: u32,
    pub dim: u32,
    pub hidden_dim: u32,
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    pub vocab_size: u32,
    pub max_seq: u32,
    pub rope_theta: f32,
    pub rms_eps: f32,
    pub rope_neox: u32,
}

#[repr(C)]
struct KolibryMetalLayerDescC {
    attn_norm_f32: *const f32,
    ffn_norm_f32: *const f32,
    wq_packed: *const u8,
    wq_scale: f32,
    wk_packed: *const u8,
    wk_scale: f32,
    wv_packed: *const u8,
    wv_scale: f32,
    wo_packed: *const u8,
    wo_scale: f32,
    w_gate_packed: *const u8,
    w_gate_scale: f32,
    w_up_packed: *const u8,
    w_up_scale: f32,
    w_down_packed: *const u8,
    w_down_scale: f32,
    steer_vec_f32: *const f32,
    steer_alpha: f32,
}

#[derive(Copy, Clone)]
pub struct MetalLayerWeights<'a> {
    pub attn_norm_f32: &'a [f32],
    pub ffn_norm_f32: &'a [f32],
    pub wq_packed: &'a [u8],
    pub wq_scale: f32,
    pub wk_packed: &'a [u8],
    pub wk_scale: f32,
    pub wv_packed: &'a [u8],
    pub wv_scale: f32,
    pub wo_packed: &'a [u8],
    pub wo_scale: f32,
    pub w_gate_packed: &'a [u8],
    pub w_gate_scale: f32,
    pub w_up_packed: &'a [u8],
    pub w_up_scale: f32,
    pub w_down_packed: &'a [u8],
    pub w_down_scale: f32,
    pub steer_vec_f32: Option<&'a [f32]>,
    pub steer_alpha: f32,
}

#[derive(Copy, Clone)]
pub struct Pack5DiffOverlay<'a> {
    pub base_pack5: &'a [u8],
    pub base_scale: f32,
    pub delta_pack5: &'a [u8],
    pub delta_scale: f32,
    pub rows: usize,
    pub cols: usize,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum GpuError {
    DeviceUnavailable,
    AllocationFailed,
    InvalidDimensions,
    BridgeFailed(i32),
}

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DeviceUnavailable => f.write_str("Metal device or shader pipeline unavailable"),
            Self::AllocationFailed => f.write_str("Metal shared buffer allocation failed"),
            Self::InvalidDimensions => f.write_str("invalid tensor dimensions or slice lengths"),
            Self::BridgeFailed(rc) => write!(f, "Metal command buffer failed with code {rc}"),
        }
    }
}

impl std::error::Error for GpuError {}

unsafe extern "C" {
    fn kolibry_metal_ctx_create_from_data(
        metallib_bytes: *const u8,
        metallib_len: usize,
        name_out: *mut c_char,
        name_cap: usize,
        max_working_set_out: *mut u64,
    ) -> *mut c_void;
    fn kolibry_metal_ctx_destroy(ctx_ptr: *mut c_void);

    fn kolibry_metal_scratch_create(
        ctx_ptr: *mut c_void,
        cap_w: usize,
        cap_x: usize,
        cap_y: usize,
    ) -> *mut c_void;
    fn kolibry_metal_scratch_destroy(scratch_ptr: *mut c_void);
    fn kolibry_metal_scratch_upload_w(
        scratch_ptr: *mut c_void,
        w: *const u8,
        bytes: usize,
    ) -> i32;
    fn kolibry_metal_scratch_upload_x(
        scratch_ptr: *mut c_void,
        x: *const c_void,
        bytes: usize,
    ) -> i32;
    fn kolibry_metal_scratch_gemv_i8_exact(
        ctx_ptr: *mut c_void,
        scratch_ptr: *mut c_void,
        rows: u32,
        cols: u32,
        y_out: *mut i32,
    ) -> i32;
    fn kolibry_metal_scratch_gemv_lut_f32(
        ctx_ptr: *mut c_void,
        scratch_ptr: *mut c_void,
        rows: u32,
        cols: u32,
        scale: f32,
        iters: u32,
        y_out: *mut f32,
    ) -> i32;
    fn kolibry_metal_scratch_gemv_pack5_f32(
        ctx_ptr: *mut c_void,
        scratch_ptr: *mut c_void,
        rows: u32,
        cols: u32,
        scale: f32,
        add_residual: u32,
        iters: u32,
        y_out: *mut f32,
    ) -> i32;
    fn kolibry_metal_run_pack5_diff_f32(
        ctx_ptr: *mut c_void,
        w_base: *const u8,
        w_base_bytes: usize,
        base_scale: f32,
        w_delta: *const u8,
        w_delta_bytes: usize,
        delta_scale: f32,
        x_h16: *const u16,
        y_out: *mut f32,
        rows: u32,
        cols: u32,
        iters: u32,
    ) -> i32;

    fn kolibry_metal_run_int2_g32_i8(
        ctx_ptr: *mut c_void,
        codes: *const u8,
        codes_bytes: usize,
        scales_q: *const u8,
        scales_bytes: usize,
        x: *const i8,
        y_out: *mut i32,
        rows: u32,
        cols: u32,
    ) -> i32;

    fn kolibry_metal_run_q4k_f32(
        ctx_ptr: *mut c_void,
        blocks: *const u8,
        blocks_bytes: usize,
        x_h16: *const u16,
        y_out: *mut f32,
        rows: u32,
        cols: u32,
    ) -> i32;

    fn kolibry_metal_model_create(
        ctx_ptr: *mut c_void,
        cfg: *const MetalModelConfig,
        token_emb_f32: *const f32,
        lm_head_packed: *const u8,
        lm_head_scale: f32,
        norm_out_f32: *const f32,
        layers_in: *const KolibryMetalLayerDescC,
    ) -> *mut c_void;
    fn kolibry_metal_model_destroy(model_ptr: *mut c_void);
    fn kolibry_metal_model_forward(
        model_ptr: *mut c_void,
        token_id: u32,
        pos: u32,
        next_token_out: *mut u32,
        logits_out: *mut f32,
    ) -> i32;
}

/// Convert `f32` to IEEE-754 binary16 bit representation.
#[inline]
pub fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        return if mant == 0 {
            sign | 0x7C00
        } else {
            sign | 0x7E00 | ((mant >> 13) as u16)
        };
    }

    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (14 - new_exp);
        return sign | (m as u16);
    }
    sign | ((new_exp as u16) << 10) | ((mant >> 13) as u16)
}

/// Convert IEEE-754 binary16 bit representation to `f32`.
#[inline]
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;

    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127u32 - 14u32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x03FF) << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

pub struct MetalContext {
    ptr: NonNull<c_void>,
    device_name: String,
    max_working_set_bytes: u64,
}

unsafe impl Send for MetalContext {}
unsafe impl Sync for MetalContext {}

impl Drop for MetalContext {
    fn drop(&mut self) {
        unsafe { kolibry_metal_ctx_destroy(self.ptr.as_ptr()) };
    }
}

impl MetalContext {
    pub fn new() -> Result<Self, GpuError> {
        let mut name_buf = [0u8; 128];
        let mut working_set = 0u64;
        let ptr = unsafe {
            kolibry_metal_ctx_create_from_data(
                KOLIBRY_METALLIB_BYTES.as_ptr(),
                KOLIBRY_METALLIB_BYTES.len(),
                name_buf.as_mut_ptr().cast::<c_char>(),
                name_buf.len(),
                &mut working_set,
            )
        };
        let Some(nn) = NonNull::new(ptr) else {
            return Err(GpuError::DeviceUnavailable);
        };
        let name = unsafe { CStr::from_ptr(name_buf.as_ptr().cast::<c_char>()) }
            .to_string_lossy()
            .into_owned();
        Ok(Self {
            ptr: nn,
            device_name: name,
            max_working_set_bytes: working_set,
        })
    }

    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    pub fn max_working_set_bytes(&self) -> u64 {
        self.max_working_set_bytes
    }

    pub fn create_gemv_scratch(
        &self,
        cap_w_bytes: usize,
        cap_x_bytes: usize,
        cap_y_bytes: usize,
    ) -> Result<MetalGemvScratch, GpuError> {
        let ptr = unsafe {
            kolibry_metal_scratch_create(self.ptr.as_ptr(), cap_w_bytes, cap_x_bytes, cap_y_bytes)
        };
        let Some(nn) = NonNull::new(ptr) else {
            return Err(GpuError::AllocationFailed);
        };
        Ok(MetalGemvScratch { ptr: nn })
    }

    pub fn gemv_int2_g32_i8(
        &self,
        codes: &[u8],
        scales_q: &[u8],
        x: &[i8],
        y_out: &mut [i32],
        rows: usize,
        cols: usize,
    ) -> Result<(), GpuError> {
        if rows == 0 || cols == 0 || !cols.is_multiple_of(128) {
            return Err(GpuError::InvalidDimensions);
        }
        let n_blocks = cols / 128;
        if codes.len() < rows * n_blocks * X2_BLOCK_BYTES
            || scales_q.len() < rows * n_blocks * 4
            || x.len() < cols
            || y_out.len() < rows
        {
            return Err(GpuError::InvalidDimensions);
        }
        let rc = unsafe {
            kolibry_metal_run_int2_g32_i8(
                self.ptr.as_ptr(),
                codes.as_ptr(),
                rows * n_blocks * X2_BLOCK_BYTES,
                scales_q.as_ptr(),
                rows * n_blocks * 4,
                x.as_ptr(),
                y_out.as_mut_ptr(),
                rows as u32,
                cols as u32,
            )
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(GpuError::BridgeFailed(rc))
        }
    }

    pub fn gemv_q4k_f32(
        &self,
        blocks: &[BlockQ4K],
        x_h16: &[u16],
        y_out: &mut [f32],
        rows: usize,
        cols: usize,
    ) -> Result<(), GpuError> {
        if rows == 0 || cols == 0 || !cols.is_multiple_of(256) {
            return Err(GpuError::InvalidDimensions);
        }
        let n_blocks = cols / 256;
        if blocks.len() < rows * n_blocks || x_h16.len() < cols || y_out.len() < rows {
            return Err(GpuError::InvalidDimensions);
        }
        let byte_len = rows * n_blocks * core::mem::size_of::<BlockQ4K>();
        let rc = unsafe {
            kolibry_metal_run_q4k_f32(
                self.ptr.as_ptr(),
                blocks.as_ptr().cast::<u8>(),
                byte_len,
                x_h16.as_ptr(),
                y_out.as_mut_ptr(),
                rows as u32,
                cols as u32,
            )
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(GpuError::BridgeFailed(rc))
        }
    }

    pub fn gemv_pack5_diff_overlay_f32(
        &self,
        overlay: Pack5DiffOverlay<'_>,
        x_h16: &[u16],
        y_out: Option<&mut [f32]>,
        iters: u32,
    ) -> Result<(), GpuError> {
        let needed = overlay.rows * overlay.cols.div_ceil(5);
        if overlay.rows == 0
            || overlay.cols == 0
            || overlay.base_pack5.len() < needed
            || overlay.delta_pack5.len() < needed
            || x_h16.len() < overlay.cols
        {
            return Err(GpuError::InvalidDimensions);
        }
        let out_ptr = match y_out {
            Some(buf) => {
                if buf.len() < overlay.rows {
                    return Err(GpuError::InvalidDimensions);
                }
                buf.as_mut_ptr()
            }
            None => core::ptr::null_mut(),
        };
        let rc = unsafe {
            kolibry_metal_run_pack5_diff_f32(
                self.ptr.as_ptr(),
                overlay.base_pack5.as_ptr(),
                needed,
                overlay.base_scale,
                overlay.delta_pack5.as_ptr(),
                needed,
                overlay.delta_scale,
                x_h16.as_ptr(),
                out_ptr,
                overlay.rows as u32,
                overlay.cols as u32,
                iters,
            )
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(GpuError::BridgeFailed(rc))
        }
    }
}

pub struct MetalGemvScratch {
    ptr: NonNull<c_void>,
}

unsafe impl Send for MetalGemvScratch {}

impl Drop for MetalGemvScratch {
    fn drop(&mut self) {
        unsafe { kolibry_metal_scratch_destroy(self.ptr.as_ptr()) };
    }
}

impl MetalGemvScratch {
    pub fn upload_weights(&mut self, w_packed: &[u8]) -> Result<(), GpuError> {
        let rc = unsafe {
            kolibry_metal_scratch_upload_w(self.ptr.as_ptr(), w_packed.as_ptr(), w_packed.len())
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(GpuError::BridgeFailed(rc))
        }
    }

    pub fn upload_x_i8(&mut self, x: &[i8]) -> Result<(), GpuError> {
        let rc = unsafe {
            kolibry_metal_scratch_upload_x(
                self.ptr.as_ptr(),
                x.as_ptr().cast::<c_void>(),
                x.len(),
            )
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(GpuError::BridgeFailed(rc))
        }
    }

    pub fn upload_x_f16(&mut self, x_h16: &[u16]) -> Result<(), GpuError> {
        let rc = unsafe {
            kolibry_metal_scratch_upload_x(
                self.ptr.as_ptr(),
                x_h16.as_ptr().cast::<c_void>(),
                core::mem::size_of_val(x_h16),
            )
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(GpuError::BridgeFailed(rc))
        }
    }

    pub fn gemv_i8_exact(
        &mut self,
        ctx: &MetalContext,
        rows: usize,
        cols: usize,
        y_out: &mut [i32],
    ) -> Result<(), GpuError> {
        if y_out.len() < rows {
            return Err(GpuError::InvalidDimensions);
        }
        let rc = unsafe {
            kolibry_metal_scratch_gemv_i8_exact(
                ctx.ptr.as_ptr(),
                self.ptr.as_ptr(),
                rows as u32,
                cols as u32,
                y_out.as_mut_ptr(),
            )
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(GpuError::BridgeFailed(rc))
        }
    }

    pub fn gemv_lut_f32(
        &mut self,
        ctx: &MetalContext,
        rows: usize,
        cols: usize,
        scale: f32,
        iters: u32,
        y_out: Option<&mut [f32]>,
    ) -> Result<(), GpuError> {
        let out_ptr = match y_out {
            Some(buf) => {
                if buf.len() < rows {
                    return Err(GpuError::InvalidDimensions);
                }
                buf.as_mut_ptr()
            }
            None => core::ptr::null_mut(),
        };
        let rc = unsafe {
            kolibry_metal_scratch_gemv_lut_f32(
                ctx.ptr.as_ptr(),
                self.ptr.as_ptr(),
                rows as u32,
                cols as u32,
                scale,
                iters,
                out_ptr,
            )
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(GpuError::BridgeFailed(rc))
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_pack5_inner(
        &mut self,
        ctx: &MetalContext,
        rows: usize,
        cols: usize,
        scale: f32,
        add_residual: bool,
        iters: u32,
        y_out: Option<&mut [f32]>,
    ) -> Result<(), GpuError> {
        let out_ptr = match y_out {
            Some(buf) => {
                if buf.len() < rows {
                    return Err(GpuError::InvalidDimensions);
                }
                buf.as_mut_ptr()
            }
            None => core::ptr::null_mut(),
        };
        let rc = unsafe {
            kolibry_metal_scratch_gemv_pack5_f32(
                ctx.ptr.as_ptr(),
                self.ptr.as_ptr(),
                rows as u32,
                cols as u32,
                scale,
                u32::from(add_residual),
                iters,
                out_ptr,
            )
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(GpuError::BridgeFailed(rc))
        }
    }

    pub fn gemv_pack5_f32(
        &mut self,
        ctx: &MetalContext,
        rows: usize,
        cols: usize,
        scale: f32,
        iters: u32,
        y_out: Option<&mut [f32]>,
    ) -> Result<(), GpuError> {
        self.run_pack5_inner(ctx, rows, cols, scale, false, iters, y_out)
    }

    pub fn gemv_pack5_add_f32(
        &mut self,
        ctx: &MetalContext,
        rows: usize,
        cols: usize,
        scale: f32,
        iters: u32,
        y_out: Option<&mut [f32]>,
    ) -> Result<(), GpuError> {
        self.run_pack5_inner(ctx, rows, cols, scale, true, iters, y_out)
    }
}

pub struct MetalResidentModel {
    ptr: NonNull<c_void>,
    vocab_size: usize,
}

unsafe impl Send for MetalResidentModel {}

impl Drop for MetalResidentModel {
    fn drop(&mut self) {
        unsafe { kolibry_metal_model_destroy(self.ptr.as_ptr()) };
    }
}

impl MetalResidentModel {
    pub fn new(
        ctx: &MetalContext,
        cfg: MetalModelConfig,
        token_emb_f32: &[f32],
        lm_head_packed: &[u8],
        lm_head_scale: f32,
        norm_out_f32: &[f32],
        layers: &[MetalLayerWeights<'_>],
    ) -> Result<Self, GpuError> {
        if layers.len() != cfg.n_layers as usize
            || cfg.dim == 0
            || cfg.n_heads == 0
            || cfg.n_kv_heads == 0
            || !cfg.n_heads.is_multiple_of(cfg.n_kv_heads)
        {
            return Err(GpuError::InvalidDimensions);
        }
        let dim = cfg.dim as usize;
        let q_dim = (cfg.n_heads * cfg.head_dim) as usize;
        let kv_dim = (cfg.n_kv_heads * cfg.head_dim) as usize;
        let hid = cfg.hidden_dim as usize;
        let vocab = cfg.vocab_size as usize;
        let dim_packed = dim.div_ceil(4);
        let qdim_packed = q_dim.div_ceil(4);
        let hid_packed = hid.div_ceil(4);

        if token_emb_f32.len() < vocab * dim
            || norm_out_f32.len() < dim
            || lm_head_packed.len() < vocab * dim_packed
        {
            return Err(GpuError::InvalidDimensions);
        }

        let mut c_layers = Vec::with_capacity(layers.len());
        for l in layers {
            if l.attn_norm_f32.len() < dim
                || l.ffn_norm_f32.len() < dim
                || l.wq_packed.len() < q_dim * dim_packed
                || l.wk_packed.len() < kv_dim * dim_packed
                || l.wv_packed.len() < kv_dim * dim_packed
                || l.wo_packed.len() < dim * qdim_packed
                || l.w_gate_packed.len() < hid * dim_packed
                || l.w_up_packed.len() < hid * dim_packed
                || l.w_down_packed.len() < dim * hid_packed
                || l.steer_vec_f32.is_some_and(|v| v.len() < dim)
            {
                return Err(GpuError::InvalidDimensions);
            }
            c_layers.push(KolibryMetalLayerDescC {
                attn_norm_f32: l.attn_norm_f32.as_ptr(),
                ffn_norm_f32: l.ffn_norm_f32.as_ptr(),
                wq_packed: l.wq_packed.as_ptr(),
                wq_scale: l.wq_scale,
                wk_packed: l.wk_packed.as_ptr(),
                wk_scale: l.wk_scale,
                wv_packed: l.wv_packed.as_ptr(),
                wv_scale: l.wv_scale,
                wo_packed: l.wo_packed.as_ptr(),
                wo_scale: l.wo_scale,
                w_gate_packed: l.w_gate_packed.as_ptr(),
                w_gate_scale: l.w_gate_scale,
                w_up_packed: l.w_up_packed.as_ptr(),
                w_up_scale: l.w_up_scale,
                w_down_packed: l.w_down_packed.as_ptr(),
                w_down_scale: l.w_down_scale,
                steer_vec_f32: l.steer_vec_f32.map_or(core::ptr::null(), <[f32]>::as_ptr),
                steer_alpha: l.steer_alpha,
            });
        }

        let ptr = unsafe {
            kolibry_metal_model_create(
                ctx.ptr.as_ptr(),
                &cfg,
                token_emb_f32.as_ptr(),
                lm_head_packed.as_ptr(),
                lm_head_scale,
                norm_out_f32.as_ptr(),
                c_layers.as_ptr(),
            )
        };
        let Some(nn) = NonNull::new(ptr) else {
            return Err(GpuError::AllocationFailed);
        };
        Ok(Self {
            ptr: nn,
            vocab_size: vocab,
        })
    }

    pub fn forward_next_token(&mut self, token_id: u32, pos: u32) -> Result<u32, GpuError> {
        let mut next = 0u32;
        let rc = unsafe {
            kolibry_metal_model_forward(
                self.ptr.as_ptr(),
                token_id,
                pos,
                &mut next,
                core::ptr::null_mut(),
            )
        };
        if rc == 0 {
            Ok(next)
        } else {
            Err(GpuError::BridgeFailed(rc))
        }
    }

    pub fn forward_logits(
        &mut self,
        token_id: u32,
        pos: u32,
        logits_out: &mut [f32],
    ) -> Result<u32, GpuError> {
        if logits_out.len() < self.vocab_size {
            return Err(GpuError::InvalidDimensions);
        }
        let mut next = 0u32;
        let rc = unsafe {
            kolibry_metal_model_forward(
                self.ptr.as_ptr(),
                token_id,
                pos,
                &mut next,
                logits_out.as_mut_ptr(),
            )
        };
        if rc == 0 {
            Ok(next)
        } else {
            Err(GpuError::BridgeFailed(rc))
        }
    }
}
