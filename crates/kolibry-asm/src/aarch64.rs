//! AArch64 bare-metal inline-assembly SIMD kernels (`NEON`, `FEAT_DotProd`, cycle counters).
//!
//! All assembly blocks strictly preserve AAPCS64 callee-saved SIMD registers `v8..v15`
//! and perform zero floating-point operations.

use kolibry_core::f16_bits_to_q16;
use kolibry_core::quant::BlockQ8_0;

/// Non-faulting AArch64 L1 temporal cache prefetch hint (`prfm pldl1keep`).
#[inline(always)]
pub fn prefetch_l1_aarch64(ptr: *const u8) {
    if !ptr.is_null() {
        // SAFETY: `prfm pldl1keep` is a non-faulting hint instruction on AArch64.
        unsafe {
            core::arch::asm!(
                "prfm pldl1keep, [{p}]",
                p = in(reg) ptr,
                options(nostack, preserves_flags)
            );
        }
    }
}

/// Read the AArch64 EL0 virtual counter (`cntvct_el0`) after an `isb` barrier.
#[inline]
pub fn read_cntvct_el0() -> u64 {
    let out: u64;
    // SAFETY: EL0 counter register read.
    unsafe {
        core::arch::asm!(
            "isb",
            "mrs {out}, cntvct_el0",
            out = out(reg) out,
            options(nomem, nostack, preserves_flags)
        );
    }
    out
}

/// Read the AArch64 EL0 counter frequency (`cntfrq_el0`) in Hz.
#[inline]
pub fn read_cntfrq_el0() -> u64 {
    let out: u64;
    // SAFETY: Read-only EL0 frequency register.
    unsafe {
        core::arch::asm!(
            "mrs {out}, cntfrq_el0",
            out = out(reg) out,
            options(nomem, nostack, preserves_flags)
        );
    }
    out
}

/// Full-row single-row AArch64 `FEAT_DotProd` 2-bit ternary dot product.
///
/// Accumulates in dual `sdot` accumulators (`v16`, `v17`) across ALL `n_blocks` 64-weight
/// blocks, executing `addv` ONCE per row instead of every 64 elements.
#[cfg(target_feature = "dotprod")]
#[inline]
unsafe fn ternary_2bit_blocks_row_sdot_asm(
    mut w_ptr: *const u8,
    mut x_ptr: *const i8,
    mut n_blocks: usize,
) -> i32 {
    if n_blocks == 0 {
        return 0;
    }
    let out: i32;
    // SAFETY: Caller guarantees `n_blocks * 16` readable weight bytes and `n_blocks * 64`
    // readable activation bytes. Uses only caller-saved `v0..v7`, `v16..v25` (preserves `v8..v15`).
    unsafe {
        core::arch::asm!(
            "movi v16.4s, #0",
            "movi v17.4s, #0",
            "movi v20.16b, #3",
            "movi v21.16b, #1",
            "2:",
            "ld1 {{v0.16b}}, [{w}], #16",
            "ld4 {{v4.16b, v5.16b, v6.16b, v7.16b}}, [{x}], #64",
            "prfm pldl1keep, [{w}, #64]",
            "prfm pldl1keep, [{x}, #256]",
            "ushr v1.16b, v0.16b, #2",
            "ushr v2.16b, v0.16b, #4",
            "ushr v3.16b, v0.16b, #6",
            "and v0.16b, v0.16b, v20.16b",
            "and v1.16b, v1.16b, v20.16b",
            "and v2.16b, v2.16b, v20.16b",
            "cmeq v22.16b, v0.16b, v20.16b",
            "cmeq v23.16b, v1.16b, v20.16b",
            "cmeq v24.16b, v2.16b, v20.16b",
            "cmeq v25.16b, v3.16b, v20.16b",
            "sub v0.16b, v0.16b, v21.16b",
            "sub v1.16b, v1.16b, v21.16b",
            "sub v2.16b, v2.16b, v21.16b",
            "sub v3.16b, v3.16b, v21.16b",
            "bic v0.16b, v0.16b, v22.16b",
            "bic v1.16b, v1.16b, v23.16b",
            "bic v2.16b, v2.16b, v24.16b",
            "bic v3.16b, v3.16b, v25.16b",
            "sdot v16.4s, v0.16b, v4.16b",
            "sdot v17.4s, v1.16b, v5.16b",
            "sdot v16.4s, v2.16b, v6.16b",
            "sdot v17.4s, v3.16b, v7.16b",
            "subs {cnt}, {cnt}, #1",
            "b.ne 2b",
            "add v16.4s, v16.4s, v17.4s",
            "addv s16, v16.4s",
            "umov {out:w}, v16.s[0]",
            w = inout(reg) w_ptr,
            x = inout(reg) x_ptr,
            cnt = inout(reg) n_blocks,
            out = lateout(reg) out,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _,
            out("v4") _, out("v5") _, out("v6") _, out("v7") _,
            out("v16") _, out("v17") _, out("v20") _, out("v21") _,
            out("v22") _, out("v23") _, out("v24") _, out("v25") _,
            options(nostack, readonly)
        );
    }
    let _ = (w_ptr, x_ptr, n_blocks);
    out
}

/// 4-row simultaneous AArch64 `FEAT_DotProd` GEMV kernel over `n_blocks > 0` 64-weight blocks.
///
/// Loads `x` ONCE (`ld4 {v4..v7}, [x], #64`), unpacks 4 weight rows, accumulates into
/// `v16..v19`, and executes `addv` ONCE per output row at loop exit. Preserves `v8..v15`.
#[cfg(target_feature = "dotprod")]
#[inline]
unsafe fn ternary_2bit_blocks_4row_sdot_asm(
    mut w0: *const u8,
    mut w1: *const u8,
    mut w2: *const u8,
    mut w3: *const u8,
    mut x_ptr: *const i8,
    mut n_blocks: usize,
) -> [i32; 4] {
    if n_blocks == 0 {
        return [0; 4];
    }
    let o0: i32;
    let o1: i32;
    let o2: i32;
    let o3: i32;
    // SAFETY: Caller guarantees `n_blocks * 16` bytes at each `w0..w3` and `n_blocks * 64` at `x_ptr`.
    // Preserves `v8..v15` (touches only `v0..v7` and `v16..v25`).
    unsafe {
        core::arch::asm!(
            "movi v16.4s, #0",
            "movi v17.4s, #0",
            "movi v18.4s, #0",
            "movi v19.4s, #0",
            "movi v20.16b, #3",
            "movi v21.16b, #1",
            "2:",
            "ld4 {{v4.16b, v5.16b, v6.16b, v7.16b}}, [{x}], #64",
            "prfm pldl1keep, [{x}, #256]",
            // Row 0
            "ld1 {{v0.16b}}, [{w0}], #16",
            "prfm pldl1keep, [{w0}, #64]",
            "ushr v1.16b, v0.16b, #2",
            "ushr v2.16b, v0.16b, #4",
            "ushr v3.16b, v0.16b, #6",
            "and v0.16b, v0.16b, v20.16b",
            "and v1.16b, v1.16b, v20.16b",
            "and v2.16b, v2.16b, v20.16b",
            "cmeq v22.16b, v0.16b, v20.16b",
            "cmeq v23.16b, v1.16b, v20.16b",
            "cmeq v24.16b, v2.16b, v20.16b",
            "cmeq v25.16b, v3.16b, v20.16b",
            "sub v0.16b, v0.16b, v21.16b",
            "sub v1.16b, v1.16b, v21.16b",
            "sub v2.16b, v2.16b, v21.16b",
            "sub v3.16b, v3.16b, v21.16b",
            "bic v0.16b, v0.16b, v22.16b",
            "bic v1.16b, v1.16b, v23.16b",
            "bic v2.16b, v2.16b, v24.16b",
            "bic v3.16b, v3.16b, v25.16b",
            "sdot v16.4s, v0.16b, v4.16b",
            "sdot v16.4s, v1.16b, v5.16b",
            "sdot v16.4s, v2.16b, v6.16b",
            "sdot v16.4s, v3.16b, v7.16b",
            // Row 1
            "ld1 {{v0.16b}}, [{w1}], #16",
            "prfm pldl1keep, [{w1}, #64]",
            "ushr v1.16b, v0.16b, #2",
            "ushr v2.16b, v0.16b, #4",
            "ushr v3.16b, v0.16b, #6",
            "and v0.16b, v0.16b, v20.16b",
            "and v1.16b, v1.16b, v20.16b",
            "and v2.16b, v2.16b, v20.16b",
            "cmeq v22.16b, v0.16b, v20.16b",
            "cmeq v23.16b, v1.16b, v20.16b",
            "cmeq v24.16b, v2.16b, v20.16b",
            "cmeq v25.16b, v3.16b, v20.16b",
            "sub v0.16b, v0.16b, v21.16b",
            "sub v1.16b, v1.16b, v21.16b",
            "sub v2.16b, v2.16b, v21.16b",
            "sub v3.16b, v3.16b, v21.16b",
            "bic v0.16b, v0.16b, v22.16b",
            "bic v1.16b, v1.16b, v23.16b",
            "bic v2.16b, v2.16b, v24.16b",
            "bic v3.16b, v3.16b, v25.16b",
            "sdot v17.4s, v0.16b, v4.16b",
            "sdot v17.4s, v1.16b, v5.16b",
            "sdot v17.4s, v2.16b, v6.16b",
            "sdot v17.4s, v3.16b, v7.16b",
            // Row 2
            "ld1 {{v0.16b}}, [{w2}], #16",
            "prfm pldl1keep, [{w2}, #64]",
            "ushr v1.16b, v0.16b, #2",
            "ushr v2.16b, v0.16b, #4",
            "ushr v3.16b, v0.16b, #6",
            "and v0.16b, v0.16b, v20.16b",
            "and v1.16b, v1.16b, v20.16b",
            "and v2.16b, v2.16b, v20.16b",
            "cmeq v22.16b, v0.16b, v20.16b",
            "cmeq v23.16b, v1.16b, v20.16b",
            "cmeq v24.16b, v2.16b, v20.16b",
            "cmeq v25.16b, v3.16b, v20.16b",
            "sub v0.16b, v0.16b, v21.16b",
            "sub v1.16b, v1.16b, v21.16b",
            "sub v2.16b, v2.16b, v21.16b",
            "sub v3.16b, v3.16b, v21.16b",
            "bic v0.16b, v0.16b, v22.16b",
            "bic v1.16b, v1.16b, v23.16b",
            "bic v2.16b, v2.16b, v24.16b",
            "bic v3.16b, v3.16b, v25.16b",
            "sdot v18.4s, v0.16b, v4.16b",
            "sdot v18.4s, v1.16b, v5.16b",
            "sdot v18.4s, v2.16b, v6.16b",
            "sdot v18.4s, v3.16b, v7.16b",
            // Row 3
            "ld1 {{v0.16b}}, [{w3}], #16",
            "prfm pldl1keep, [{w3}, #64]",
            "ushr v1.16b, v0.16b, #2",
            "ushr v2.16b, v0.16b, #4",
            "ushr v3.16b, v0.16b, #6",
            "and v0.16b, v0.16b, v20.16b",
            "and v1.16b, v1.16b, v20.16b",
            "and v2.16b, v2.16b, v20.16b",
            "cmeq v22.16b, v0.16b, v20.16b",
            "cmeq v23.16b, v1.16b, v20.16b",
            "cmeq v24.16b, v2.16b, v20.16b",
            "cmeq v25.16b, v3.16b, v20.16b",
            "sub v0.16b, v0.16b, v21.16b",
            "sub v1.16b, v1.16b, v21.16b",
            "sub v2.16b, v2.16b, v21.16b",
            "sub v3.16b, v3.16b, v21.16b",
            "bic v0.16b, v0.16b, v22.16b",
            "bic v1.16b, v1.16b, v23.16b",
            "bic v2.16b, v2.16b, v24.16b",
            "bic v3.16b, v3.16b, v25.16b",
            "sdot v19.4s, v0.16b, v4.16b",
            "sdot v19.4s, v1.16b, v5.16b",
            "sdot v19.4s, v2.16b, v6.16b",
            "sdot v19.4s, v3.16b, v7.16b",
            "subs {cnt}, {cnt}, #1",
            "b.ne 2b",
            // Horizontal add ONCE per row!
            "addv s16, v16.4s",
            "addv s17, v17.4s",
            "addv s18, v18.4s",
            "addv s19, v19.4s",
            "umov {o0:w}, v16.s[0]",
            "umov {o1:w}, v17.s[0]",
            "umov {o2:w}, v18.s[0]",
            "umov {o3:w}, v19.s[0]",
            w0 = inout(reg) w0,
            w1 = inout(reg) w1,
            w2 = inout(reg) w2,
            w3 = inout(reg) w3,
            x = inout(reg) x_ptr,
            cnt = inout(reg) n_blocks,
            o0 = lateout(reg) o0,
            o1 = lateout(reg) o1,
            o2 = lateout(reg) o2,
            o3 = lateout(reg) o3,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _,
            out("v4") _, out("v5") _, out("v6") _, out("v7") _,
            out("v16") _, out("v17") _, out("v18") _, out("v19") _,
            out("v20") _, out("v21") _, out("v22") _, out("v23") _,
            out("v24") _, out("v25") _,
            options(nostack, readonly)
        );
    }
    let _ = (w0, w1, w2, w3, x_ptr, n_blocks);
    [o0, o1, o2, o3]
}

/// Baseline AArch64 NEON 64-lane 2-bit ternary dot product without `FEAT_DotProd` (`aarch64-unknown-none`).
#[cfg(any(not(target_feature = "dotprod"), test))]
#[inline]
pub fn ternary_2bit_dot_64_neon_baseline(packed: &[u8; 16], activations: &[i8; 64]) -> i32 {
    let out: i32;
    // SAFETY: Valid 16-byte / 64-byte slices; preserves `v8..v15`.
    unsafe {
        core::arch::asm!(
            "ld1 {{v0.16b}}, [{p}]",
            "ld4 {{v4.16b, v5.16b, v6.16b, v7.16b}}, [{a}]",
            "movi v20.16b, #3",
            "movi v21.16b, #1",
            "ushr v1.16b, v0.16b, #2",
            "ushr v2.16b, v0.16b, #4",
            "ushr v3.16b, v0.16b, #6",
            "and v0.16b, v0.16b, v20.16b",
            "and v1.16b, v1.16b, v20.16b",
            "and v2.16b, v2.16b, v20.16b",
            "cmeq v22.16b, v0.16b, v20.16b",
            "cmeq v23.16b, v1.16b, v20.16b",
            "cmeq v24.16b, v2.16b, v20.16b",
            "cmeq v25.16b, v3.16b, v20.16b",
            "sub v0.16b, v0.16b, v21.16b",
            "sub v1.16b, v1.16b, v21.16b",
            "sub v2.16b, v2.16b, v21.16b",
            "sub v3.16b, v3.16b, v21.16b",
            "bic v0.16b, v0.16b, v22.16b",
            "bic v1.16b, v1.16b, v23.16b",
            "bic v2.16b, v2.16b, v24.16b",
            "bic v3.16b, v3.16b, v25.16b",
            "smull v16.8h, v0.8b, v4.8b",
            "smull2 v17.8h, v0.16b, v4.16b",
            "smull v18.8h, v1.8b, v5.8b",
            "smull2 v19.8h, v1.16b, v5.16b",
            "smlal v16.8h, v2.8b, v6.8b",
            "smlal2 v17.8h, v2.16b, v6.16b",
            "smlal v18.8h, v3.8b, v7.8b",
            "smlal2 v19.8h, v3.16b, v7.16b",
            "add v16.8h, v16.8h, v18.8h",
            "add v17.8h, v17.8h, v19.8h",
            "add v16.8h, v16.8h, v17.8h",
            "saddlv s16, v16.8h",
            "umov {out:w}, v16.s[0]",
            p = in(reg) packed.as_ptr(),
            a = in(reg) activations.as_ptr(),
            out = lateout(reg) out,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _,
            out("v4") _, out("v5") _, out("v6") _, out("v7") _,
            out("v16") _, out("v17") _, out("v18") _, out("v19") _,
            out("v20") _, out("v21") _, out("v22") _, out("v23") _,
            out("v24") _, out("v25") _,
            options(nostack, readonly, pure, preserves_flags)
        );
    }
    out
}

#[inline]
fn ternary_2bit_row_tail(row_w: &[u8], x: &[i8], full_blocks: usize, tail_cols: usize) -> i32 {
    let base_b = full_blocks * 16;
    let base_c = full_blocks * 64;
    let mut acc = 0i32;
    for c in 0..tail_cols {
        let code = (row_w[base_b + (c >> 2)] >> ((c & 3) << 1)) & 3;
        let wv = i32::from(code == 2) - i32::from(code == 0);
        acc += wv * (x[base_c + c] as i32);
    }
    acc
}

/// High-throughput 4-row tiled AArch64 NEON 2-bit ternary GEMV (`y_out[..rows] = W * x`).
pub fn ternary_2bit_gemv_4row_neon(
    w_packed: &[u8],
    x: &[i8],
    y_out: &mut [i32],
    rows: usize,
    cols: usize,
) {
    assert!(y_out.len() >= rows && x.len() >= cols);
    let stride = cols.div_ceil(4);
    assert!(w_packed.len() >= rows.saturating_mul(stride));
    if rows == 0 {
        return;
    }
    if cols == 0 {
        y_out[..rows].fill(0);
        return;
    }

    let full_blocks = cols / 64;
    let tail_cols = cols - full_blocks * 64;

    let mut r = 0usize;
    #[cfg(target_feature = "dotprod")]
    {
        while r + 4 <= rows {
            let p0 = w_packed[r * stride..].as_ptr();
            let p1 = w_packed[(r + 1) * stride..].as_ptr();
            let p2 = w_packed[(r + 2) * stride..].as_ptr();
            let p3 = w_packed[(r + 3) * stride..].as_ptr();
            // SAFETY: Pointers cover `full_blocks * 16` readable weight bytes and `full_blocks * 64` activations.
            let mut acc4 = unsafe {
                ternary_2bit_blocks_4row_sdot_asm(p0, p1, p2, p3, x.as_ptr(), full_blocks)
            };
            if tail_cols > 0 {
                for k in 0..4 {
                    let row_w = &w_packed[(r + k) * stride..(r + k + 1) * stride];
                    acc4[k] += ternary_2bit_row_tail(row_w, x, full_blocks, tail_cols);
                }
            }
            y_out[r..r + 4].copy_from_slice(&acc4);
            r += 4;
        }
        while r < rows {
            let row_w = &w_packed[r * stride..(r + 1) * stride];
            // SAFETY: Covered by slice assertions above.
            let mut acc = unsafe {
                ternary_2bit_blocks_row_sdot_asm(row_w.as_ptr(), x.as_ptr(), full_blocks)
            };
            if tail_cols > 0 {
                acc += ternary_2bit_row_tail(row_w, x, full_blocks, tail_cols);
            }
            y_out[r] = acc;
            r += 1;
        }
    }

    #[cfg(not(target_feature = "dotprod"))]
    {
        while r < rows {
            let row_w = &w_packed[r * stride..(r + 1) * stride];
            let mut acc = 0i32;
            for blk in 0..full_blocks {
                let w_blk: &[u8; 16] = (&row_w[blk * 16..(blk + 1) * 16]).try_into().unwrap();
                let x_blk: &[i8; 64] = (&x[blk * 64..(blk + 1) * 64]).try_into().unwrap();
                acc += ternary_2bit_dot_64_neon_baseline(w_blk, x_blk);
            }
            if tail_cols > 0 {
                acc += ternary_2bit_row_tail(row_w, x, full_blocks, tail_cols);
            }
            y_out[r] = acc;
            r += 1;
        }
    }
}

/// Colibri `int2-g32` (`{-10, -3, +3, +10}`) 128-element block dot product via AArch64 `tbl` + `sdot`.
#[cfg(target_feature = "dotprod")]
#[inline]
pub fn int2_g32_block_dot_neon(block: &[u8; 32], q: &[u8; 4], x: &[i8; 128]) -> i32 {
    static LUT16: [i8; 16] = [-10, -3, 3, 10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    let mut x_ptr = x.as_ptr();
    let s0: i32;
    let s1: i32;
    let s2: i32;
    let s3: i32;
    // SAFETY: Fixed-size slices; preserves `v8..v15`.
    unsafe {
        core::arch::asm!(
            "ld1 {{v21.16b}}, [{lut}]",
            "movi v20.16b, #3",
            "ld1 {{v0.16b, v1.16b}}, [{w}]",
            // g = 0
            "and v2.16b, v0.16b, v20.16b",
            "and v3.16b, v1.16b, v20.16b",
            "tbl v2.16b, {{v21.16b}}, v2.16b",
            "tbl v3.16b, {{v21.16b}}, v3.16b",
            "ld1 {{v4.16b, v5.16b}}, [{x}], #32",
            "movi v16.4s, #0",
            "sdot v16.4s, v2.16b, v4.16b",
            "sdot v16.4s, v3.16b, v5.16b",
            "addv s16, v16.4s",
            "umov {s0:w}, v16.s[0]",
            // g = 1
            "ushr v2.16b, v0.16b, #2",
            "ushr v3.16b, v1.16b, #2",
            "and v2.16b, v2.16b, v20.16b",
            "and v3.16b, v3.16b, v20.16b",
            "tbl v2.16b, {{v21.16b}}, v2.16b",
            "tbl v3.16b, {{v21.16b}}, v3.16b",
            "ld1 {{v4.16b, v5.16b}}, [{x}], #32",
            "movi v17.4s, #0",
            "sdot v17.4s, v2.16b, v4.16b",
            "sdot v17.4s, v3.16b, v5.16b",
            "addv s17, v17.4s",
            "umov {s1:w}, v17.s[0]",
            // g = 2
            "ushr v2.16b, v0.16b, #4",
            "ushr v3.16b, v1.16b, #4",
            "and v2.16b, v2.16b, v20.16b",
            "and v3.16b, v3.16b, v20.16b",
            "tbl v2.16b, {{v21.16b}}, v2.16b",
            "tbl v3.16b, {{v21.16b}}, v3.16b",
            "ld1 {{v4.16b, v5.16b}}, [{x}], #32",
            "movi v18.4s, #0",
            "sdot v18.4s, v2.16b, v4.16b",
            "sdot v18.4s, v3.16b, v5.16b",
            "addv s18, v18.4s",
            "umov {s2:w}, v18.s[0]",
            // g = 3
            "ushr v2.16b, v0.16b, #6",
            "ushr v3.16b, v1.16b, #6",
            "tbl v2.16b, {{v21.16b}}, v2.16b",
            "tbl v3.16b, {{v21.16b}}, v3.16b",
            "ld1 {{v4.16b, v5.16b}}, [{x}]",
            "movi v19.4s, #0",
            "sdot v19.4s, v2.16b, v4.16b",
            "sdot v19.4s, v3.16b, v5.16b",
            "addv s19, v19.4s",
            "umov {s3:w}, v19.s[0]",
            lut = in(reg) LUT16.as_ptr(),
            w = in(reg) block.as_ptr(),
            x = inout(reg) x_ptr,
            s0 = lateout(reg) s0,
            s1 = lateout(reg) s1,
            s2 = lateout(reg) s2,
            s3 = lateout(reg) s3,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _,
            out("v4") _, out("v5") _,
            out("v16") _, out("v17") _, out("v18") _, out("v19") _,
            out("v20") _, out("v21") _,
            options(nostack, readonly, preserves_flags)
        );
    }
    let _ = x_ptr;
    s0 * (q[0] as i32) + s1 * (q[1] as i32) + s2 * (q[2] as i32) + s3 * (q[3] as i32)
}

#[cfg(target_feature = "dotprod")]
#[inline]
pub fn q8_0_raw_dot_i8_neon(qs: &[i8; 32], x: &[i8; 32]) -> i32 {
    let out: i32;
    // SAFETY: Fixed 32-byte inputs; preserves `v8..v15`.
    unsafe {
        core::arch::asm!(
            "ld1 {{v0.16b, v1.16b}}, [{w}]",
            "ld1 {{v2.16b, v3.16b}}, [{x}]",
            "movi v16.4s, #0",
            "sdot v16.4s, v0.16b, v2.16b",
            "sdot v16.4s, v1.16b, v3.16b",
            "addv s16, v16.4s",
            "umov {out:w}, v16.s[0]",
            w = in(reg) qs.as_ptr(),
            x = in(reg) x.as_ptr(),
            out = lateout(reg) out,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v16") _,
            options(nostack, readonly, pure, preserves_flags)
        );
    }
    out
}

pub fn q8_0_dot_q16_neon(blocks: &[BlockQ8_0], x: &[i8]) -> i64 {
    assert!(x.len() >= blocks.len() * 32);
    let mut acc_q16 = 0i64;
    for (bi, blk) in blocks.iter().enumerate() {
        let xb: &[i8; 32] = (&x[bi * 32..(bi + 1) * 32]).try_into().unwrap();
        let raw = {
            #[cfg(target_feature = "dotprod")]
            {
                let qs_ptr = (&raw const blk.qs).cast::<[i8; 32]>();
                // SAFETY: `blk.qs` has size 32 and `[i8; 32]` requires alignment 1.
                q8_0_raw_dot_i8_neon(unsafe { &*qs_ptr }, xb)
            }
            #[cfg(not(target_feature = "dotprod"))]
            {
                kolibry_core::q8_0_raw_dot_i8(blk, xb)
            }
        };
        acc_q16 += (raw as i64) * (f16_bits_to_q16(blk.d_f16) as i64);
    }
    acc_q16
}

/// 4-stage AArch64 NEON 16-element Fast Walsh-Hadamard Transform (`sqadd`/`sqsub` butterfly).
#[inline]
pub fn hadamard_wht_16_neon(block: &mut [i32; 16]) {
    // SAFETY: Exclusive `&mut [i32; 16]`; touches only `v0..v7` and `v16..v19` (preserves `v8..v15`).
    unsafe {
        core::arch::asm!(
            "ld1 {{v0.4s, v1.4s, v2.4s, v3.4s}}, [{p}]",
            // Stage 1 (h = 1)
            "uzp1 v4.4s, v0.4s, v1.4s",
            "uzp2 v5.4s, v0.4s, v1.4s",
            "uzp1 v6.4s, v2.4s, v3.4s",
            "uzp2 v7.4s, v2.4s, v3.4s",
            "sqadd v16.4s, v4.4s, v5.4s",
            "sqsub v17.4s, v4.4s, v5.4s",
            "sqadd v18.4s, v6.4s, v7.4s",
            "sqsub v19.4s, v6.4s, v7.4s",
            // Stage 2 (h = 2)
            "uzp1 v4.4s, v16.4s, v17.4s",
            "uzp2 v5.4s, v16.4s, v17.4s",
            "uzp1 v6.4s, v18.4s, v19.4s",
            "uzp2 v7.4s, v18.4s, v19.4s",
            "sqadd v16.4s, v4.4s, v5.4s",
            "sqsub v17.4s, v4.4s, v5.4s",
            "sqadd v18.4s, v6.4s, v7.4s",
            "sqsub v19.4s, v6.4s, v7.4s",
            // Stage 3 (h = 4)
            "uzp1 v4.4s, v16.4s, v17.4s",
            "uzp2 v5.4s, v16.4s, v17.4s",
            "uzp1 v6.4s, v18.4s, v19.4s",
            "uzp2 v7.4s, v18.4s, v19.4s",
            "sqadd v0.4s, v4.4s, v5.4s",
            "sqsub v1.4s, v4.4s, v5.4s",
            "sqadd v2.4s, v6.4s, v7.4s",
            "sqsub v3.4s, v6.4s, v7.4s",
            // Stage 4 (h = 8)
            "sqadd v4.4s, v0.4s, v2.4s",
            "sqadd v5.4s, v1.4s, v3.4s",
            "sqsub v6.4s, v0.4s, v2.4s",
            "sqsub v7.4s, v1.4s, v3.4s",
            "st1 {{v4.4s, v5.4s, v6.4s, v7.4s}}, [{p}]",
            p = in(reg) block.as_mut_ptr(),
            out("v0") _, out("v1") _, out("v2") _, out("v3") _,
            out("v4") _, out("v5") _, out("v6") _, out("v7") _,
            out("v16") _, out("v17") _, out("v18") _, out("v19") _,
            options(nostack)
        );
    }
}

/// Compile-time 1.2 KB LUT mapping valid `pack5` byte (`0..=242`) -> 5 ternary `i8` weights.
pub const PACK5_UNPACK_LUT: [[i8; 5]; 243] = {
    let mut lut = [[0i8; 5]; 243];
    let mut i = 0usize;
    while i < 243 {
        let mut v = i;
        let mut k = 0usize;
        while k < 5 {
            lut[i][k] = (v % 3) as i8 - 1;
            v /= 3;
            k += 1;
        }
        i += 1;
    }
    lut
};

/// Bare-metal AArch64 NEON `sdot` GEMV over `omnispherepop` 1.6-bpw `pack5` rows.
///
/// Unpacks 16 `pack5` bytes (80 weights) per inner iteration and keeps all partial sums
/// resident in a NEON `4x i32` register across the full row, reducing with `addv` ONCE.
pub fn pack5_ternary_gemv_neon(
    w_pack5: &[u8],
    x: &[i8],
    y_out: &mut [i32],
    rows: usize,
    cols: usize,
) {
    let stride = cols.div_ceil(5);
    assert!(
        w_pack5.len() >= rows.saturating_mul(stride) && x.len() >= cols && y_out.len() >= rows
    );

    #[cfg(target_feature = "dotprod")]
    {
        use core::arch::aarch64::{vaddvq_s32, vdupq_n_s32};
        let full_chunks = cols / 80;
        let tail_cols = cols - full_chunks * 80;
        let mut w_tmp = [0i8; 80];

        for (r, dst) in y_out[..rows].iter_mut().enumerate() {
            let row_w = &w_pack5[r * stride..(r + 1) * stride];
            // SAFETY: `vdupq_n_s32` requires only baseline AArch64 NEON.
            let mut acc_v = unsafe { vdupq_n_s32(0) };
            for chunk in 0..full_chunks {
                let p = &row_w[chunk * 16..(chunk + 1) * 16];
                for (j, &b) in p.iter().enumerate() {
                    assert!(b < 243, "reserved pack5 byte >= 243");
                    let dptr = unsafe { w_tmp.as_mut_ptr().add(j * 5) };
                    let sptr = PACK5_UNPACK_LUT[b as usize].as_ptr();
                    unsafe { core::ptr::copy_nonoverlapping(sptr, dptr, 5) };
                }
                let wp = w_tmp.as_ptr();
                let xp = unsafe { x.as_ptr().add(chunk * 80) };
                // SAFETY: `wp` covers 80 readable bytes, `xp` covers 80 readable bytes (`cols >= (chunk + 1) * 80`),
                // `dotprod` is enabled under `#[cfg(target_feature = "dotprod")]`, and only caller-saved `v0..v7`
                // are listed as scratch registers alongside `{acc}` (`vreg`).
                unsafe {
                    core::arch::asm!(
                        "ld1 {{v0.16b, v1.16b, v2.16b, v3.16b}}, [{wp}], #64",
                        "ldr q4, [{wp}]",
                        "ld1 {{v5.16b, v6.16b, v7.16b}}, [{xp}], #48",
                        "sdot {acc:v}.4s, v0.16b, v5.16b",
                        "sdot {acc:v}.4s, v1.16b, v6.16b",
                        "sdot {acc:v}.4s, v2.16b, v7.16b",
                        "ldp q5, q6, [{xp}]",
                        "sdot {acc:v}.4s, v3.16b, v5.16b",
                        "sdot {acc:v}.4s, v4.16b, v6.16b",
                        wp = inout(reg) wp => _,
                        xp = inout(reg) xp => _,
                        acc = inout(vreg) acc_v,
                        out("v0") _, out("v1") _, out("v2") _, out("v3") _,
                        out("v4") _, out("v5") _, out("v6") _, out("v7") _,
                        options(nostack, readonly)
                    );
                }
            }
            // SAFETY: AArch64 NEON horizontal sum over final `4x i32` register lanes.
            let mut sum = unsafe { vaddvq_s32(acc_v) };
            if tail_cols > 0 {
                sum += kolibry_core::ospop_pack5_dot_scalar(
                    &row_w[full_chunks * 16..],
                    &x[full_chunks * 80..],
                    tail_cols,
                );
            }
            *dst = sum;
        }
    }

    #[cfg(not(target_feature = "dotprod"))]
    {
        let _ = PACK5_UNPACK_LUT;
        kolibry_core::ospop_pack5_gemv_scalar(w_pack5, x, y_out, rows, cols);
    }
}
