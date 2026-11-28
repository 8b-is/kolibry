//! `#![no_std]` zero-float quantization codecs, scalar dot-product oracles,
//! Colibri `int2-g32` Lloyd-Max 2-bit blocks, GGML `Q8_0`/`Q4_K` decoders,
//! H-BitLinear WHT, and BeeHive Engram/mHC Sinkhorn primitives.

use crate::ratio::{Q16_ONE, Ratio, f16_bits_to_q16, splitmix64};

/// Balanced ternary trit `{-1, 0, +1}`.
#[repr(i8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum Trit {
    Neg = -1,
    #[default]
    Zero = 0,
    Pos = 1,
}

impl Trit {
    #[inline]
    pub const fn from_i8(v: i8) -> Self {
        if v > 0 {
            Self::Pos
        } else if v < 0 {
            Self::Neg
        } else {
            Self::Zero
        }
    }

    #[inline]
    pub const fn encode_mlx_2bit(self) -> u8 {
        match self {
            Self::Neg => 0,
            Self::Zero => 1,
            Self::Pos => 2,
        }
    }

    #[inline]
    pub const fn decode_mlx_2bit(bits: u8) -> Self {
        match bits & 3 {
            0 => Self::Neg,
            2 => Self::Pos,
            _ => Self::Zero,
        }
    }
}

#[inline]
pub const fn pack_mlx_ternary_4(t: [Trit; 4]) -> u8 {
    t[0].encode_mlx_2bit()
        | (t[1].encode_mlx_2bit() << 2)
        | (t[2].encode_mlx_2bit() << 4)
        | (t[3].encode_mlx_2bit() << 6)
}

pub fn pack_mlx_ternary_row(trits: &[Trit], packed_out: &mut [u8]) -> usize {
    let needed = trits.len().div_ceil(4);
    assert!(packed_out.len() >= needed, "packed_out buffer too small");
    for (b, dst) in packed_out[..needed].iter_mut().enumerate() {
        let base = b * 4;
        let t0 = trits[base];
        let t1 = if base + 1 < trits.len() { trits[base + 1] } else { Trit::Zero };
        let t2 = if base + 2 < trits.len() { trits[base + 2] } else { Trit::Zero };
        let t3 = if base + 3 < trits.len() { trits[base + 3] } else { Trit::Zero };
        *dst = pack_mlx_ternary_4([t0, t1, t2, t3]);
    }
    needed
}

pub fn unpack_mlx_ternary_row(packed: &[u8], cols: usize, trits_out: &mut [Trit]) {
    let needed = cols.div_ceil(4);
    assert!(packed.len() >= needed, "packed buffer too small");
    assert!(trits_out.len() >= cols, "trits_out buffer too small");
    for (c, dst) in trits_out[..cols].iter_mut().enumerate() {
        let code = (packed[c >> 2] >> ((c & 3) * 2)) & 3;
        *dst = Trit::decode_mlx_2bit(code);
    }
}

/// BitNet b1.58 AbsMean ternary weight quantizer in Q15.16 (`sum_j |w_j| / n` threshold).
pub fn quantize_weights_ternary_absmean_q16(weights_q16: &[i32], out_trits: &mut [Trit]) -> Ratio {
    assert_eq!(weights_q16.len(), out_trits.len(), "length mismatch");
    let n = weights_q16.len();
    if n == 0 {
        return Ratio::ZERO;
    }
    let mut sum_abs: u128 = 0;
    for &w in weights_q16 {
        sum_abs += (w as i64).unsigned_abs() as u128;
    }
    if sum_abs == 0 {
        out_trits.fill(Trit::Zero);
        return Ratio::ZERO;
    }
    let two_n = (n as u128) * 2;
    for (&w, dst) in weights_q16.iter().zip(out_trits.iter_mut()) {
        let abs_w = (w as i64).unsigned_abs() as u128;
        *dst = if two_n * abs_w > sum_abs {
            if w > 0 { Trit::Pos } else { Trit::Neg }
        } else {
            Trit::Zero
        };
    }
    Ratio::from_u128(sum_abs, (n as u128) * (Q16_ONE as u128))
}

#[inline]
pub fn ternary_2bit_dot_scalar(packed: &[u8], x: &[i8], cols: usize) -> i32 {
    let needed = cols.div_ceil(4);
    assert!(packed.len() >= needed, "packed buffer too small");
    assert!(x.len() >= cols, "activation slice too small");
    let full = cols >> 2;
    let mut acc = 0i32;
    for (b, &byte) in packed[..full].iter().enumerate() {
        let base = b << 2;
        for lane in 0..4 {
            let c = (byte >> (lane * 2)) & 3;
            let s = i32::from(c == 2) - i32::from(c == 0);
            acc += s * (x[base + lane] as i32);
        }
    }
    let rem = cols & 3;
    if rem != 0 {
        let tail = packed[full];
        let base = full << 2;
        for lane in 0..rem {
            let c = (tail >> (lane * 2)) & 3;
            let s = i32::from(c == 2) - i32::from(c == 0);
            acc += s * (x[base + lane] as i32);
        }
    }
    acc
}

pub fn ternary_2bit_gemv_scalar(
    w_packed: &[u8],
    x: &[i8],
    y_out: &mut [i32],
    rows: usize,
    cols: usize,
) {
    let stride = cols.div_ceil(4);
    assert!(w_packed.len() >= rows.saturating_mul(stride));
    assert!(x.len() >= cols && y_out.len() >= rows);
    for (r, dst) in y_out[..rows].iter_mut().enumerate() {
        *dst = ternary_2bit_dot_scalar(&w_packed[r * stride..(r + 1) * stride], x, cols);
    }
}

// ---------------------------------------------------------------------------
// BITCOS Sparse Ternary Packing & Scalar Oracle (arXiv:2609.16338)
// ---------------------------------------------------------------------------

pub fn bitcos_pack_into(
    trits: &[Trit],
    presence_out: &mut [u8],
    signs_out: &mut [u8],
) -> (usize, usize) {
    let p_bytes = trits.len().div_ceil(8);
    assert!(presence_out.len() >= p_bytes);
    let nnz = trits.iter().filter(|&&t| !matches!(t, Trit::Zero)).count();
    let s_bytes = nnz.div_ceil(8);
    assert!(signs_out.len() >= s_bytes);

    presence_out[..p_bytes].fill(0);
    signs_out[..s_bytes].fill(0);

    let mut s_idx = 0usize;
    for (i, &t) in trits.iter().enumerate() {
        match t {
            Trit::Zero => {}
            Trit::Pos => {
                presence_out[i >> 3] |= 1u8 << (i & 7);
                signs_out[s_idx >> 3] |= 1u8 << (s_idx & 7);
                s_idx += 1;
            }
            Trit::Neg => {
                presence_out[i >> 3] |= 1u8 << (i & 7);
                s_idx += 1;
            }
        }
    }
    (nnz, s_bytes)
}

pub fn bitcos_dot_i8(len: usize, presence: &[u8], signs: &[u8], x: &[i8]) -> i32 {
    let p_bytes = len.div_ceil(8);
    assert!(presence.len() >= p_bytes && x.len() >= len);
    let mut acc = 0i32;
    let mut s_idx = 0usize;
    let rem = len & 7;
    for (b, &raw) in presence[..p_bytes].iter().enumerate() {
        let mut p = raw;
        if b + 1 == p_bytes && rem != 0 {
            p &= (1u8 << rem) - 1;
        }
        let base = b << 3;
        while p != 0 {
            let bit = p.trailing_zeros() as usize;
            p &= p - 1;
            let sign_bit = (signs[s_idx >> 3] >> (s_idx & 7)) & 1;
            s_idx += 1;
            let xv = x[base + bit] as i32;
            if sign_bit != 0 {
                acc += xv;
            } else {
                acc -= xv;
            }
        }
    }
    acc
}

pub fn bitcos_gemv_scalar(
    presence: &[u8],
    signs: &[u8],
    row_sign_byte_offsets: &[u32],
    x: &[i8],
    y_out: &mut [i32],
    rows: usize,
    cols: usize,
) {
    let p_stride = cols.div_ceil(8);
    assert!(presence.len() >= rows.saturating_mul(p_stride));
    assert!(row_sign_byte_offsets.len() >= rows && x.len() >= cols && y_out.len() >= rows);
    for r in 0..rows {
        let off = row_sign_byte_offsets[r] as usize;
        y_out[r] = bitcos_dot_i8(cols, &presence[r * p_stride..(r + 1) * p_stride], &signs[off..], x);
    }
}

#[inline]
pub const fn bitcos_effective_bpw(len: usize, nnz: usize) -> Ratio {
    Ratio::new((len + nnz) as i64, len as u64)
}

// ---------------------------------------------------------------------------
// Colibri int2-g32 Lloyd-Max 2-bit Format (c/int2_g32.h)
// ---------------------------------------------------------------------------

/// Lloyd-Max 4-level integer alphabet for Gaussian weights: {-10, -3, +3, +10}.
pub const X2_LEVELS: [i8; 4] = [-10, -3, 3, 10];
pub const X2_BLOCK_ELEMS: usize = 128;
pub const X2_BLOCK_BYTES: usize = 32;
pub const X2_GROUP_ELEMS: usize = 32;

/// Exact pure-integer Colibri `int2-g32` dot product for one 128-element block
/// returning per-group `i32` partial sums weighted by `q_group[0..4]`.
#[inline]
pub fn int2_g32_block_dot_i8(block: &[u8; 32], q: &[u8; 4], x: &[i8; 128]) -> i32 {
    let mut total = 0i32;
    for (g, &qg) in q.iter().enumerate() {
        let sh = g * 2;
        let xb = &x[g * 32..(g + 1) * 32];
        let mut s = 0i32;
        for (j, &xv) in xb.iter().enumerate() {
            let code = ((block[j] >> sh) & 3) as usize;
            s += (X2_LEVELS[code] as i32) * (xv as i32);
        }
        total += s * (qg as i32);
    }
    total
}

/// Scalar Colibri `int2-g32` weighted dot product over `cols` (`cols % 128 == 0`).
pub fn int2_g32_dot_scalar(codes: &[u8], q: &[u8], x: &[i8], cols: usize) -> i32 {
    assert!(cols.is_multiple_of(X2_BLOCK_ELEMS));
    let n_blocks = cols / X2_BLOCK_ELEMS;
    assert!(codes.len() >= n_blocks * X2_BLOCK_BYTES);
    assert!(q.len() >= n_blocks * 4 && x.len() >= cols);
    let mut acc = 0i32;
    for b in 0..n_blocks {
        let blk: &[u8; 32] = (&codes[b * 32..(b + 1) * 32]).try_into().unwrap();
        let qg: &[u8; 4] = (&q[b * 4..(b + 1) * 4]).try_into().unwrap();
        let xb: &[i8; 128] = (&x[b * 128..(b + 1) * 128]).try_into().unwrap();
        acc += int2_g32_block_dot_i8(blk, qg, xb);
    }
    acc
}

/// Pack 128 quantized 2-bit codes (`0..=3`) into a single Colibri `int2-g32` 32-byte block.
#[inline]
pub fn pack_int2_g32_block(codes_128: &[u8; 128], out: &mut [u8; 32]) {
    for (j, dst) in out.iter_mut().enumerate() {
        *dst = (codes_128[j] & 3)
            | ((codes_128[j + 32] & 3) << 2)
            | ((codes_128[j + 64] & 3) << 4)
            | ((codes_128[j + 96] & 3) << 6);
    }
}

// ---------------------------------------------------------------------------
// Pure-Integer GGML Q8_0 (34 B / 32) and Q4_K (144 B / 256) Block Decoders
// ---------------------------------------------------------------------------

#[repr(C, packed)]
#[derive(Copy, Clone, Debug)]
pub struct BlockQ8_0 {
    pub d_f16: u16,
    pub qs: [i8; 32],
}

#[repr(C, packed)]
#[derive(Copy, Clone, Debug)]
pub struct BlockQ4K {
    pub d_f16: u16,
    pub dmin_f16: u16,
    pub scales: [u8; 12],
    pub qs: [u8; 128],
}

/// Raw unscaled `i32` dot product over one GGML `Q8_0` block (`32` weights).
#[inline]
pub fn q8_0_raw_dot_i8(blk: &BlockQ8_0, x: &[i8; 32]) -> i32 {
    let mut s = 0i32;
    for i in 0..32 {
        s += (blk.qs[i] as i32) * (x[i] as i32);
    }
    s
}

/// Scaled Q15.16 dot product over a slice of `Q8_0` blocks against `i8` activations.
pub fn q8_0_dot_q16_scalar(blocks: &[BlockQ8_0], x: &[i8]) -> i64 {
    assert!(x.len() >= blocks.len() * 32);
    let mut acc_q16 = 0i64;
    for (bi, blk) in blocks.iter().enumerate() {
        let xb: &[i8; 32] = (&x[bi * 32..(bi + 1) * 32]).try_into().unwrap();
        let d_q16 = f16_bits_to_q16(blk.d_f16) as i64;
        acc_q16 += (q8_0_raw_dot_i8(blk, xb) as i64) * d_q16;
    }
    acc_q16
}

#[inline]
pub const fn q4k_scale_min(j: usize, scales: &[u8; 12]) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        let sc = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);
        let mn = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        (sc, mn)
    }
}

/// Pure-integer Q15.16 dot product over GGML `Q4_K` blocks against `i8` activations.
pub fn q4_k_dot_q16_scalar(blocks: &[BlockQ4K], x: &[i8]) -> i64 {
    assert!(x.len() >= blocks.len() * 256);
    let mut acc_q16 = 0i64;
    for (bi, blk) in blocks.iter().enumerate() {
        let d_q16 = f16_bits_to_q16(blk.d_f16) as i64;
        let dmin_q16 = f16_bits_to_q16(blk.dmin_f16) as i64;
        let xb = &x[bi * 256..(bi + 1) * 256];

        let mut sum_pos = 0i64;
        let mut sum_min = 0i64;
        for chunk in 0..4 {
            let qs = &blk.qs[chunk * 32..(chunk + 1) * 32];
            let (sc0, mn0) = q4k_scale_min(chunk * 2, &blk.scales);
            let (sc1, mn1) = q4k_scale_min(chunk * 2 + 1, &blk.scales);
            let x0 = &xb[chunk * 64..chunk * 64 + 32];
            let x1 = &xb[chunk * 64 + 32..chunk * 64 + 64];

            let mut qsum0 = 0i32;
            let mut xsum0 = 0i32;
            let mut qsum1 = 0i32;
            let mut xsum1 = 0i32;
            for l in 0..32 {
                let q = qs[l];
                let xv0 = x0[l] as i32;
                let xv1 = x1[l] as i32;
                qsum0 += ((q & 0x0F) as i32) * xv0;
                xsum0 += xv0;
                qsum1 += ((q >> 4) as i32) * xv1;
                xsum1 += xv1;
            }
            sum_pos += (qsum0 as i64) * (sc0 as i64) + (qsum1 as i64) * (sc1 as i64);
            sum_min += (xsum0 as i64) * (mn0 as i64) + (xsum1 as i64) * (mn1 as i64);
        }
        acc_q16 += sum_pos * d_q16 - sum_min * dmin_q16;
    }
    acc_q16
}

// ---------------------------------------------------------------------------
// H-BitLinear Fast Walsh-Hadamard & BeeHive Engram / mHC Sinkhorn
// ---------------------------------------------------------------------------

pub fn hadamard_wht_inplace_i32(x: &mut [i32]) -> bool {
    let n = x.len();
    if n == 0 || !n.is_power_of_two() {
        return false;
    }
    let mut h = 1usize;
    while h < n {
        let step = h << 1;
        let mut i = 0;
        while i < n {
            for j in 0..h {
                let a = x[i + j];
                let b = x[i + j + h];
                x[i + j] = a.saturating_add(b);
                x[i + j + h] = a.saturating_sub(b);
            }
            i += step;
        }
        h = step;
    }
    true
}

/// Multi-head Engram N-gram prime-XOR table indexer (`DeepSeek Engram`).
#[derive(Copy, Clone, Debug)]
pub struct EngramHasher {
    pub table_slots: u64,
    pub seed: u64,
}

impl EngramHasher {
    #[inline]
    pub const fn hash_ngram(&self, tokens: &[u32], head: u32) -> usize {
        if self.table_slots == 0 {
            return 0;
        }
        let mut h = self.seed ^ ((head as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut i = 0usize;
        while i < tokens.len() {
            h = splitmix64(h ^ (tokens[i] as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
            i += 1;
        }
        (h % self.table_slots) as usize
    }
}

/// 4x4 doubly-stochastic Sinkhorn-Knopp projection in fixed Q15.16 (`mHC`).
pub fn mhc_sinkhorn_4x4_q16(mat: &mut [[i32; 4]; 4], iters: usize) {
    for row in mat.iter_mut() {
        for slot in row.iter_mut() {
            if *slot <= 0 {
                *slot = 1;
            }
        }
    }
    for _ in 0..iters {
        for row in mat.iter_mut() {
            let sum: i64 = row.iter().map(|&v| v as i64).sum();
            if sum > 0 {
                for slot in row.iter_mut() {
                    *slot = ((((*slot as i64) * (Q16_ONE as i64)) + (sum >> 1)) / sum) as i32;
                }
            }
        }
        for c in 0..4 {
            let sum: i64 = (0..4).map(|r| mat[r][c] as i64).sum();
            if sum > 0 {
                for row in mat.iter_mut() {
                    row[c] = ((((row[c] as i64) * (Q16_ONE as i64)) + (sum >> 1)) / sum) as i32;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{EpochBumpArena, gcd_binary_u64, isqrt_u64};

    #[test]
    fn ratio_gcd_and_f16_q16_exact() {
        assert_eq!(gcd_binary_u64(48, 180), 12);
        assert_eq!(Ratio::new(12, 8), Ratio { p: 3, q: 2 });
        assert_eq!(Ratio::new(1, 2).to_q16(), Q16_ONE / 2);
        assert_eq!(isqrt_u64(144), 12);
        assert_eq!(f16_bits_to_q16(0x3C00), Q16_ONE); // 1.0
        assert_eq!(f16_bits_to_q16(0xC000), -2 * Q16_ONE); // -2.0
        assert_eq!(f16_bits_to_q16(0x3800), Q16_ONE / 2); // 0.5
        assert_eq!(f16_bits_to_q16(0x0000), 0);
    }

    #[test]
    fn arena_alloc_zeroed_and_int2_g32_pack_dot() {
        let mut backing = [0xAAu8; 512];
        let mut arena = EpochBumpArena::new(&mut backing);
        let a = arena.alloc_slice_zeroed::<i32>(16).unwrap();
        assert!(a.iter().all(|&v| v == 0));
        let b = arena.alloc_slice_zeroed::<u64>(8).unwrap();
        assert!(b.iter().all(|&v| v == 0));
        assert!(arena.alloc_slice_zeroed::<u64>(64).is_none());
        arena.reset();
        assert_eq!(arena.used(), 0);

        let mut codes = [0u8; 128];
        for (i, slot) in codes.iter_mut().enumerate() {
            *slot = (i & 3) as u8;
        }
        let mut blk = [0u8; 32];
        pack_int2_g32_block(&codes, &mut blk);
        let q = [1u8, 2, 3, 4];
        let mut x = [0i8; 128];
        for (i, slot) in x.iter_mut().enumerate() {
            *slot = ((i % 15) as i8) - 7;
        }
        let mut expected = 0i32;
        for g in 0..4 {
            let mut s = 0i32;
            for j in 0..32 {
                s += (X2_LEVELS[codes[g * 32 + j] as usize] as i32) * (x[g * 32 + j] as i32);
            }
            expected += s * (q[g] as i32);
        }
        assert_eq!(int2_g32_block_dot_i8(&blk, &q, &x), expected);
    }

    #[test]
    fn q8_0_and_q4_k_integer_decoders() {
        let blk = BlockQ8_0 {
            d_f16: 0x3800, // 0.5
            qs: [2i8; 32],
        };
        let x = [3i8; 32];
        // 32 * 2 * 3 = 192; * 0.5 = 96.0 -> 96 * Q16_ONE
        assert_eq!(q8_0_dot_q16_scalar(&[blk], &x), 96i64 * (Q16_ONE as i64));

        let mut q4 = BlockQ4K {
            d_f16: 0x3C00, // 1.0
            dmin_f16: 0x0000,
            scales: [0u8; 12],
            qs: [0x11u8; 128], // low=1, high=1 everywhere
        };
        q4.scales[0] = 1;
        q4.scales[1] = 1;
        let x256 = [1i8; 256];
        // First 2 sub-blocks (64 elements) have q=1, scale=1, rest scale=0 -> dot = 64 * Q16_ONE.
        assert_eq!(q4_k_dot_q16_scalar(&[q4], &x256), 64i64 * (Q16_ONE as i64));
    }
}
