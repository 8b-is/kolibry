//! Cross-architecture bare-metal SIMD & inline assembly kernels for Kolibry (`#![no_std]`).

#![cfg_attr(not(test), no_std)]

#[cfg(target_arch = "aarch64")]
pub mod aarch64;
#[cfg(target_arch = "x86_64")]
pub mod x86_64;

use kolibry_core::{BlockQ8_0, X2_BLOCK_BYTES, X2_BLOCK_ELEMS, hadamard_wht_inplace_i32};

/// Active compile-time ISA label reported by telemetry & CLI banners.
#[inline]
pub const fn active_isa_name() -> &'static str {
    #[cfg(target_arch = "aarch64")]
    {
        #[cfg(target_feature = "dotprod")]
        {
            "aarch64-neon-4row-sdot"
        }
        #[cfg(not(target_feature = "dotprod"))]
        {
            "aarch64-neon-baseline"
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        #[cfg(all(
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "avx512vnni"
        ))]
        {
            "x86_64-avx512vnni"
        }
        #[cfg(all(
            target_feature = "avx2",
            not(all(
                target_feature = "avx512f",
                target_feature = "avx512bw",
                target_feature = "avx512vnni"
            ))
        ))]
        {
            "x86_64-avx2"
        }
        #[cfg(not(target_feature = "avx2"))]
        {
            "x86_64-scalar"
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        "scalar"
    }
}

/// Bare-metal `omnispherepop` 1.6-bpw `pack5` ternary GEMV (`y_out[..rows] = W * x`).
#[inline]
pub fn pack5_ternary_gemv(
    w_pack5: &[u8],
    x: &[i8],
    y_out: &mut [i32],
    rows: usize,
    cols: usize,
) {
    #[cfg(target_arch = "aarch64")]
    {
        aarch64::pack5_ternary_gemv_neon(w_pack5, x, y_out, rows, cols);
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        kolibry_core::ospop_pack5_gemv_scalar(w_pack5, x, y_out, rows, cols);
    }
}

/// In-place saturating Q15.16 contrastive activation steering (`h += (alpha * steer) >> 16`).
#[inline]
pub fn steer_residual_add_q16(hidden_q16: &mut [i32], steer_q16: &[i32], alpha_q16: i32) {
    assert_eq!(hidden_q16.len(), steer_q16.len(), "steering vector dim mismatch");
    for (h, &s) in hidden_q16.iter_mut().zip(steer_q16.iter()) {
        let delta = ((s as i64) * (alpha_q16 as i64)) >> 16;
        let next = (*h as i64) + delta;
        *h = next.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
    }
}

/// 4-row tiled 2-bit packed ternary GEMV (`y_out[..rows] = W * x`).
#[inline]
pub fn ternary_2bit_gemv(
    w_packed: &[u8],
    x: &[i8],
    y_out: &mut [i32],
    rows: usize,
    cols: usize,
) {
    #[cfg(target_arch = "aarch64")]
    {
        aarch64::ternary_2bit_gemv_4row_neon(w_packed, x, y_out, rows, cols);
    }
    #[cfg(target_arch = "x86_64")]
    {
        x86_64::ternary_2bit_gemv_x86(w_packed, x, y_out, rows, cols);
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        kolibry_core::ternary_2bit_gemv_scalar(w_packed, x, y_out, rows, cols);
    }
}

/// Colibri `int2-g32` weighted dot product (`cols % 128 == 0`).
#[inline]
pub fn int2_g32_dot(codes: &[u8], q: &[u8], x: &[i8], cols: usize) -> i32 {
    #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
    {
        assert!(cols.is_multiple_of(X2_BLOCK_ELEMS));
        let n_blocks = cols / X2_BLOCK_ELEMS;
        assert!(codes.len() >= n_blocks * X2_BLOCK_BYTES);
        assert!(q.len() >= n_blocks * 4 && x.len() >= cols);
        let mut acc = 0i32;
        for b in 0..n_blocks {
            let blk: &[u8; 32] = (&codes[b * 32..(b + 1) * 32]).try_into().unwrap();
            let qg: &[u8; 4] = (&q[b * 4..(b + 1) * 4]).try_into().unwrap();
            let xb: &[i8; 128] = (&x[b * 128..(b + 1) * 128]).try_into().unwrap();
            acc += aarch64::int2_g32_block_dot_neon(blk, qg, xb);
        }
        acc
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "dotprod")))]
    {
        let _ = (X2_BLOCK_BYTES, X2_BLOCK_ELEMS);
        kolibry_core::int2_g32_dot_scalar(codes, q, x, cols)
    }
}

/// Pure-integer GGML `Q8_0` dot product in Q15.16.
#[inline]
pub fn q8_0_dot_q16(blocks: &[BlockQ8_0], x: &[i8]) -> i64 {
    #[cfg(target_arch = "aarch64")]
    {
        aarch64::q8_0_dot_q16_neon(blocks, x)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        kolibry_core::q8_0_dot_q16_scalar(blocks, x)
    }
}

/// In-place 16-element H-BitLinear Fast Walsh-Hadamard Transform.
#[inline]
pub fn hadamard_wht_16(block: &mut [i32; 16]) {
    #[cfg(target_arch = "aarch64")]
    {
        aarch64::hadamard_wht_16_neon(block);
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = hadamard_wht_inplace_i32(block);
    }
    let _ = hadamard_wht_inplace_i32;
}

#[inline]
pub fn prefetch_l1(ptr: *const u8) {
    #[cfg(target_arch = "aarch64")]
    aarch64::prefetch_l1_aarch64(ptr);
    #[cfg(target_arch = "x86_64")]
    x86_64::prefetch_l1_x86(ptr);
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let _ = ptr;
}

#[inline]
pub fn hardware_counter() -> u64 {
    #[cfg(target_arch = "aarch64")]
    {
        aarch64::read_cntvct_el0()
    }
    #[cfg(target_arch = "x86_64")]
    {
        x86_64::read_rdtsc()
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        0
    }
}

#[inline]
pub fn hardware_counter_freq_hz() -> u64 {
    #[cfg(target_arch = "aarch64")]
    {
        aarch64::read_cntfrq_el0()
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kolibry_core::splitmix64;

    #[test]
    fn four_row_ternary_gemv_exact_parity_all_shapes_and_edges() {
        let shapes = [
            (0usize, 0usize),
            (1, 1),
            (3, 73),
            (4, 128),
            (5, 192),
            (7, 259),
            (17, 131),
            (64, 512),
        ];
        let mut seed = 0x517C_C1B7_2722_0A95u64;
        for iter in 0..128u32 {
            for &(rows, cols) in &shapes {
                let stride = cols.div_ceil(4);
                let mut w = vec![0u8; rows * stride];
                let mut x = vec![0i8; cols];
                for b in &mut w {
                    seed = splitmix64(seed);
                    *b = (seed & 0xFF) as u8;
                }
                for xi in &mut x {
                    seed = splitmix64(seed);
                    *xi = ((seed >> 8) & 0xFF) as i8;
                }
                if cols >= 2 {
                    x[0] = i8::MIN;
                    x[cols - 1] = i8::MAX;
                }
                let mut expected = vec![0i32; rows];
                let mut got = vec![-999i32; rows];
                kolibry_core::ternary_2bit_gemv_scalar(&w, &x, &mut expected, rows, cols);
                ternary_2bit_gemv(&w, &x, &mut got, rows, cols);
                assert_eq!(got, expected, "iter={iter} rows={rows} cols={cols}");
            }
        }
    }

    #[test]
    fn int2_g32_q8_0_and_wht16_neon_exact_parity() {
        let mut seed = 0xDEAD_BEEF_9988_7766u64;
        for _ in 0..500 {
            let mut blk = [0u8; 32];
            for b in &mut blk {
                seed = splitmix64(seed);
                *b = (seed & 0xFF) as u8;
            }
            let q = [17u8, 43, 199, 255];
            let mut x = [0i8; 128];
            for xi in &mut x {
                seed = splitmix64(seed);
                *xi = (seed & 0xFF) as i8;
            }
            x[0] = i8::MIN;
            x[127] = i8::MAX;
            let expected = kolibry_core::int2_g32_dot_scalar(&blk, &q, &x, 128);
            let got = int2_g32_dot(&blk, &q, &x, 128);
            assert_eq!(got, expected);

            let q8 = BlockQ8_0 {
                d_f16: 0x3C00,
                qs: (&x[0..32]).try_into().unwrap(),
            };
            let q8_ref = kolibry_core::q8_0_dot_q16_scalar(&[q8], &x[32..64]);
            let q8_got = q8_0_dot_q16(&[q8], &x[32..64]);
            assert_eq!(q8_got, q8_ref);
        }

        let mut wht = [0i32; 16];
        for (i, s) in wht.iter_mut().enumerate() {
            *s = (i as i32) * 13 - 90;
        }
        let mut wht_ref = wht;
        kolibry_core::hadamard_wht_inplace_i32(&mut wht_ref);
        hadamard_wht_16(&mut wht);
        assert_eq!(wht, wht_ref);
    }

    #[test]
    fn pack5_neon_gemv_and_steering_exact_parity() {
        let mut seed = 0xCAFE_BABE_1234_5678u64;
        for &(rows, cols) in &[(0usize, 0usize), (4, 5), (13, 137), (16, 80), (32, 256)] {
            let stride = cols.div_ceil(5);
            let mut w_pack5 = vec![0u8; rows * stride];
            let mut trits = vec![kolibry_core::Trit::Zero; cols];
            for r in 0..rows {
                for (c, t) in trits.iter_mut().enumerate() {
                    seed = splitmix64(seed);
                    *t = match (seed ^ (r as u64 + c as u64)) % 3 {
                        0 => kolibry_core::Trit::Neg,
                        1 => kolibry_core::Trit::Zero,
                        _ => kolibry_core::Trit::Pos,
                    };
                }
                kolibry_core::ospop_pack5_row(&trits, &mut w_pack5[r * stride..(r + 1) * stride]);
            }
            let mut x = vec![0i8; cols];
            for xi in &mut x {
                seed = splitmix64(seed);
                *xi = (seed & 0xFF) as i8;
            }
            if cols >= 2 {
                x[0] = i8::MIN;
                x[cols - 1] = i8::MAX;
            }
            let mut expected = vec![0i32; rows];
            let mut got = vec![-777i32; rows];
            kolibry_core::ospop_pack5_gemv_scalar(&w_pack5, &x, &mut expected, rows, cols);
            pack5_ternary_gemv(&w_pack5, &x, &mut got, rows, cols);
            assert_eq!(got, expected, "pack5 parity mismatch rows={rows} cols={cols}");
        }

        let mut h = [100_000i32, -200_000, i32::MAX - 10, i32::MIN + 10];
        let s = [65_536i32, 65_536, 65_536, -65_536];
        steer_residual_add_q16(&mut h, &s, 2 * 65_536);
        assert_eq!(h, [231_072, -68_928, i32::MAX, i32::MIN]);
    }
}
