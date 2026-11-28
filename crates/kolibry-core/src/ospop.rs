//! `#![no_std]` zero-float `omnispherepop` (`ospop`) weight-programming primitives.
//!
//! Implements the exact 5-trit-per-byte `zerocpu` codec (`1.6` bits/weight), exact
//! fixed-point `Δ = 0.7 · mean(|w|)` & A6P `qdelta` (`Level 4` optimal) quantizers,
//! RLVR trit-flip anatomy counters, ternary diff overlay, and orthogonal block
//! Walsh-Hadamard rotation (`B ∈ {4, 16, 64, 256}`).

use core::fmt;

use crate::quant::Trit;
use crate::ratio::{Q16_ONE, Ratio};

/// Five balanced trits pack into one byte (`3^5 = 243 < 256` -> `1.6` bpw).
pub const OSPOP_TRITS_PER_BYTE: usize = 5;

/// Ternary base-3 positional weights for `pack5`.
pub const OSPOP_PACK5_PLACE: [u16; OSPOP_TRITS_PER_BYTE] = [1, 3, 9, 27, 81];

/// Total A6P detail levels (`0..=14`).
pub const OSPOP_A6P_LEVELS: usize = 15;

/// Empirically optimal QDelta A6P level (`δ = 1024/65536 = 0.015625`).
pub const OSPOP_A6P_OPTIMAL_LEVEL: usize = 4;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum OspopError {
    InvalidLevel,
    ReservedByte,
    LengthMismatch,
    InvalidBlockSize,
}

impl fmt::Display for OspopError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLevel => f.write_str("A6P level must be in 0..15"),
            Self::ReservedByte => f.write_str("reserved pack5 byte >= 243"),
            Self::LengthMismatch => f.write_str("buffer length mismatch for ospop operation"),
            Self::InvalidBlockSize => f.write_str("Hadamard block size must be 4, 16, 64, or 256"),
        }
    }
}

/// Fixed-point Q15.16 A6P threshold for `level` (`0..=14`): `1 << (14 - level)`.
#[inline]
pub const fn ospop_a6p_delta_q16(level: usize) -> Option<i32> {
    if level >= OSPOP_A6P_LEVELS {
        return None;
    }
    Some(1i32 << (OSPOP_A6P_LEVELS - 1 - level))
}

/// Pack balanced ternary weights 5-per-byte matching `zerocpu::ternary::pack5` bit-for-bit.
/// Digit mapping: `Neg -> 0`, `Zero -> 1`, `Pos -> 2`; tail slots pad with digit `0`.
pub fn ospop_pack5_row(trits: &[Trit], out: &mut [u8]) -> usize {
    let needed = trits.len().div_ceil(OSPOP_TRITS_PER_BYTE);
    assert!(out.len() >= needed, "pack5 output buffer too small");
    for (idx, dst) in out[..needed].iter_mut().enumerate() {
        let base = idx * OSPOP_TRITS_PER_BYTE;
        let end = (base + OSPOP_TRITS_PER_BYTE).min(trits.len());
        let mut byte = 0u16;
        for (i, &t) in trits[base..end].iter().enumerate() {
            let digit = (t as i8 + 1) as u16;
            byte += digit * OSPOP_PACK5_PLACE[i];
        }
        *dst = byte as u8;
    }
    needed
}

/// Unpack 5-per-byte ternary stream, rejecting length mismatches and reserved bytes `>= 243`.
pub fn ospop_unpack5_row(
    packed: &[u8],
    cols: usize,
    out: &mut [Trit],
) -> Result<(), OspopError> {
    let expected = cols.div_ceil(OSPOP_TRITS_PER_BYTE);
    if packed.len() != expected || out.len() < cols {
        return Err(OspopError::LengthMismatch);
    }
    for (idx, &byte) in packed.iter().enumerate() {
        if byte >= 243 {
            return Err(OspopError::ReservedByte);
        }
        let mut b = byte as u16;
        let base = idx * OSPOP_TRITS_PER_BYTE;
        let end = (base + OSPOP_TRITS_PER_BYTE).min(cols);
        for slot in &mut out[base..end] {
            let d = (b % 3) as i8 - 1;
            b /= 3;
            *slot = match d {
                -1 => Trit::Neg,
                1 => Trit::Pos,
                _ => Trit::Zero,
            };
        }
    }
    Ok(())
}

/// Scalar oracle dot product of one `pack5` ternary row against `i8` activations.
#[inline]
pub fn ospop_pack5_dot_scalar(row_pack5: &[u8], x: &[i8], cols: usize) -> i32 {
    let needed = cols.div_ceil(OSPOP_TRITS_PER_BYTE);
    assert!(row_pack5.len() >= needed && x.len() >= cols);
    let mut acc = 0i32;
    for (idx, &byte) in row_pack5[..needed].iter().enumerate() {
        assert!(byte < 243, "reserved pack5 byte >= 243");
        let mut b = byte as u16;
        let base = idx * OSPOP_TRITS_PER_BYTE;
        let end = (base + OSPOP_TRITS_PER_BYTE).min(cols);
        for &xv in &x[base..end] {
            let d = (b % 3) as i32 - 1;
            b /= 3;
            acc += d * (xv as i32);
        }
    }
    acc
}

/// Scalar matrix-vector multiply over `pack5` ternary rows (`rows x cols`).
pub fn ospop_pack5_gemv_scalar(
    w_pack5: &[u8],
    x: &[i8],
    y_out: &mut [i32],
    rows: usize,
    cols: usize,
) {
    let stride = cols.div_ceil(OSPOP_TRITS_PER_BYTE);
    assert!(w_pack5.len() >= rows.saturating_mul(stride) && x.len() >= cols && y_out.len() >= rows);
    for (r, dst) in y_out[..rows].iter_mut().enumerate() {
        let row = &w_pack5[r * stride..(r + 1) * stride];
        *dst = ospop_pack5_dot_scalar(row, x, cols);
    }
}

/// Scale-invariant integer `ospop` group quantizer with strict `Δ = 0.7 · mean(|w|)` rule.
///
/// Accepts arbitrary scaled integer magnitudes (e.g. `Q16`, `Q30`, or `Q32` for small deltas)
/// and returns the exact mean-nonzero scale `Ratio` in the same units.
pub fn ospop_quantize_group_07_i64(weights_scaled: &[i64], out_trits: &mut [Trit]) -> Ratio {
    assert_eq!(weights_scaled.len(), out_trits.len(), "length mismatch");
    let n = weights_scaled.len();
    if n == 0 {
        return Ratio::ZERO;
    }

    let mut sum_abs: u128 = 0;
    for &w in weights_scaled {
        sum_abs += w.unsigned_abs() as u128;
    }
    if sum_abs == 0 {
        out_trits.fill(Trit::Zero);
        return Ratio::ZERO;
    }

    let thresh_num = 7u128 * sum_abs;
    let scale_den = 10u128 * (n as u128);

    let mut nonzero_sum: u128 = 0;
    let mut nonzero_cnt: u128 = 0;
    for (&w, dst) in weights_scaled.iter().zip(out_trits.iter_mut()) {
        let mag = (w.unsigned_abs() as u128) * scale_den;
        if mag > thresh_num {
            *dst = if w >= 0 { Trit::Pos } else { Trit::Neg };
            nonzero_sum += w.unsigned_abs() as u128;
            nonzero_cnt += 1;
        } else {
            *dst = Trit::Zero;
        }
    }

    if nonzero_cnt == 0 {
        Ratio::ZERO
    } else {
        Ratio::from_u128(nonzero_sum, nonzero_cnt)
    }
}

/// Exact Q15.16 `zerocpu::trit` A6P `qdelta` group quantizer (inclusive `>= delta` rule).
/// Returns mean-nonzero real scale as a `Ratio` (dividing out `Q16_ONE`).
pub fn ospop_qdelta_quantize_q16(
    weights_q16: &[i32],
    level: usize,
    out_trits: &mut [Trit],
) -> Result<Ratio, OspopError> {
    if weights_q16.len() != out_trits.len() {
        return Err(OspopError::LengthMismatch);
    }
    let delta = ospop_a6p_delta_q16(level).ok_or(OspopError::InvalidLevel)?;
    if weights_q16.is_empty() {
        return Ok(Ratio::ZERO);
    }

    let mut nonzero_sum: u128 = 0;
    let mut nonzero_cnt: u128 = 0;
    for (&w, dst) in weights_q16.iter().zip(out_trits.iter_mut()) {
        if w >= delta {
            *dst = Trit::Pos;
            nonzero_sum += (w as i64).unsigned_abs() as u128;
            nonzero_cnt += 1;
        } else if w <= -delta {
            *dst = Trit::Neg;
            nonzero_sum += (w as i64).unsigned_abs() as u128;
            nonzero_cnt += 1;
        } else {
            *dst = Trit::Zero;
        }
    }

    if nonzero_cnt == 0 {
        Ok(Ratio::ZERO)
    } else {
        Ok(Ratio::from_u128(
            nonzero_sum,
            nonzero_cnt * (Q16_ONE as u128),
        ))
    }
}

/// Mechanistic transition breakdown between base and post-RLVR ternary states.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct TritFlipStats {
    pub total: usize,
    pub unchanged: usize,
    pub zero_to_nonzero: usize,
    pub nonzero_to_zero: usize,
    pub direct_sign_flips: usize,
}

impl TritFlipStats {
    #[inline]
    pub const fn total_flips(&self) -> usize {
        self.total.saturating_sub(self.unchanged)
    }

    /// Flip rate in parts per million (`0..=1_000_000`).
    #[inline]
    pub const fn flip_ppm(&self) -> u32 {
        if self.total == 0 {
            return 0;
        }
        ((self.total_flips() as u64).saturating_mul(1_000_000) / (self.total as u64)) as u32
    }
}

/// Compare two ternary arrays element-wise and classify all boundary vs sign transitions.
pub fn ospop_trit_flip_stats(base: &[Trit], target: &[Trit]) -> TritFlipStats {
    assert_eq!(base.len(), target.len(), "trit slice length mismatch");
    let mut stats = TritFlipStats {
        total: base.len(),
        ..TritFlipStats::default()
    };
    for (&b, &t) in base.iter().zip(target.iter()) {
        match (b, t) {
            (Trit::Zero, Trit::Zero)
            | (Trit::Pos, Trit::Pos)
            | (Trit::Neg, Trit::Neg) => stats.unchanged += 1,
            (Trit::Zero, _) => stats.zero_to_nonzero += 1,
            (_, Trit::Zero) => stats.nonzero_to_zero += 1,
            (Trit::Pos, Trit::Neg) | (Trit::Neg, Trit::Pos) => stats.direct_sign_flips += 1,
        }
    }
    stats
}

/// Additive 1.58-bit `ospop` diff overlay in Q15.16 fixed point:
/// `base_scale * dot(base, x) + delta_scale * dot(delta, x)`.
#[inline]
pub fn ospop_diff_overlay_dot_q16(
    base_pack5: &[u8],
    base_scale_q16: i32,
    delta_pack5: &[u8],
    delta_scale_q16: i32,
    x: &[i8],
    cols: usize,
) -> i64 {
    let db = ospop_pack5_dot_scalar(base_pack5, x, cols) as i64;
    let dd = ospop_pack5_dot_scalar(delta_pack5, x, cols) as i64;
    db * (base_scale_q16 as i64) + dd * (delta_scale_q16 as i64)
}

#[inline]
const fn round_div_pow2_i128(v: i128, shift: u32) -> i64 {
    if shift == 0 {
        return v as i64;
    }
    let half = 1i128 << (shift - 1);
    let rounded = if v >= 0 { (v + half) >> shift } else { (v - half) >> shift };
    if rounded > i64::MAX as i128 {
        i64::MAX
    } else if rounded < i64::MIN as i128 {
        i64::MIN
    } else {
        rounded as i64
    }
}

/// Orthonormal block Walsh-Hadamard transform over `i64` weights (`block_size ∈ {4, 16, 64, 256}`).
///
/// Exact integer division by `sqrt(block_size) = 2^(log2(B)/2)` ensures `W · H_B · H_B = W`
/// within 1 LSB without floating point (Mitigating outlier cliffs in 1.6-bpw PTQ).
pub fn hadamard_block_rotate_i64(vec: &mut [i64], block_size: usize) -> Result<(), OspopError> {
    let shift = match block_size {
        4 => 1u32,
        16 => 2u32,
        64 => 3u32,
        256 => 4u32,
        _ => return Err(OspopError::InvalidBlockSize),
    };
    if vec.is_empty() || !vec.len().is_multiple_of(block_size) {
        return Err(OspopError::LengthMismatch);
    }

    let mut scratch = [0i128; 256];
    for block in vec.chunks_exact_mut(block_size) {
        for (dst, &src) in scratch[..block_size].iter_mut().zip(block.iter()) {
            *dst = src as i128;
        }
        let mut h = 1usize;
        while h < block_size {
            let step = h << 1;
            let mut i = 0usize;
            while i < block_size {
                for j in 0..h {
                    let a = scratch[i + j];
                    let b = scratch[i + j + h];
                    scratch[i + j] = a + b;
                    scratch[i + j + h] = a - b;
                }
                i += step;
            }
            h = step;
        }
        for (dst, &val) in block.iter_mut().zip(scratch[..block_size].iter()) {
            *dst = round_div_pow2_i128(val, shift);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ratio::Q16_ONE;

    #[test]
    fn pack5_roundtrip_tail_and_reserved_rejection() {
        for len in [1usize, 3, 5, 7, 13, 64, 128] {
            let mut trits = [Trit::Zero; 128];
            for (i, t) in trits[..len].iter_mut().enumerate() {
                *t = match (i * 3 + 1) % 3 {
                    0 => Trit::Neg,
                    1 => Trit::Zero,
                    _ => Trit::Pos,
                };
            }
            let mut packed = [0u8; 26];
            let bytes = ospop_pack5_row(&trits[..len], &mut packed);
            assert_eq!(bytes, len.div_ceil(5));
            let mut decoded = [Trit::Zero; 128];
            ospop_unpack5_row(&packed[..bytes], len, &mut decoded[..len]).unwrap();
            assert_eq!(&decoded[..len], &trits[..len]);
        }

        let mut out = [Trit::Zero; 5];
        assert_eq!(
            ospop_unpack5_row(&[243u8], 5, &mut out),
            Err(OspopError::ReservedByte)
        );
        assert_eq!(
            ospop_unpack5_row(&[0u8], 6, &mut out),
            Err(OspopError::LengthMismatch)
        );
    }

    #[test]
    fn a6p_thresholds_and_qdelta_quantize_boundaries() {
        assert_eq!(ospop_a6p_delta_q16(0), Some(16_384));
        assert_eq!(ospop_a6p_delta_q16(OSPOP_A6P_OPTIMAL_LEVEL), Some(1_024));
        assert_eq!(ospop_a6p_delta_q16(14), Some(1));
        assert_eq!(ospop_a6p_delta_q16(15), None);

        let w = [16_384, 16_383, -16_384, 0];
        let mut out = [Trit::Zero; 4];
        let r = ospop_qdelta_quantize_q16(&w, 0, &mut out).unwrap();
        assert_eq!(out, [Trit::Pos, Trit::Zero, Trit::Neg, Trit::Zero]);
        assert_eq!(r.to_q16(), 16_384);
    }

    #[test]
    fn delta07_trit_flips_diff_overlay_and_wht_orthogonality() {
        let w_base = [100_000i64, -100_000, 10_000, 0, 90_000];
        let mut trits_base = [Trit::Zero; 5];
        let sb = ospop_quantize_group_07_i64(&w_base, &mut trits_base);
        assert_eq!(
            trits_base,
            [Trit::Pos, Trit::Neg, Trit::Zero, Trit::Zero, Trit::Pos]
        );
        assert!(sb.to_q16() > 0);

        let trits_post = [Trit::Pos, Trit::Neg, Trit::Pos, Trit::Zero, Trit::Zero];
        let flips = ospop_trit_flip_stats(&trits_base, &trits_post);
        assert_eq!(flips.unchanged, 3);
        assert_eq!(flips.zero_to_nonzero, 1);
        assert_eq!(flips.nonzero_to_zero, 1);
        assert_eq!(flips.direct_sign_flips, 0);
        assert_eq!(flips.flip_ppm(), 400_000);

        let mut p_base = [0u8; 1];
        let mut p_delta = [0u8; 1];
        ospop_pack5_row(&trits_base, &mut p_base);
        let d_trits = [Trit::Zero, Trit::Zero, Trit::Pos, Trit::Zero, Trit::Neg];
        ospop_pack5_row(&d_trits, &mut p_delta);
        let x = [2i8, -3, 5, 7, -1];
        let dot_both = ospop_diff_overlay_dot_q16(&p_base, Q16_ONE, &p_delta, Q16_ONE / 2, &x, 5);
        // base: 2 - (-3) + (-1) = 4; delta: 5 - (-1) = 6 => 4 * Q16 + 6 * Q16/2 = 7 * Q16
        assert_eq!(dot_both, 7 * (Q16_ONE as i64));

        for &bs in &[4usize, 16, 64, 256] {
            let mut v = [0i64; 256];
            for (i, slot) in v.iter_mut().enumerate() {
                *slot = ((i as i64 * 17) - 900) << 20;
            }
            let orig = v;
            hadamard_block_rotate_i64(&mut v, bs).unwrap();
            hadamard_block_rotate_i64(&mut v, bs).unwrap();
            for (a, b) in v.iter().zip(orig.iter()) {
                assert!((a - b).abs() <= 4, "block {bs}: {a} vs {b}");
            }
        }
    }
}
