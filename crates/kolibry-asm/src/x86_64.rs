//! x86_64 bare-metal SIMD intrinsics (`AVX2` & `AVX-512BW+VNNI` `vpdpbusd` full-row accumulators).

#[cfg(target_feature = "sse2")]
use core::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};

#[cfg(any(target_feature = "avx2", target_feature = "avx512vnni"))]
use kolibry_core::X2_LEVELS;

#[inline(always)]
pub fn prefetch_l1_x86(ptr: *const u8) {
    #[cfg(target_feature = "sse2")]
    if !ptr.is_null() {
        // SAFETY: `_mm_prefetch` is a non-faulting hint on x86_64.
        unsafe { _mm_prefetch(ptr.cast::<i8>(), _MM_HINT_T0) };
    }
    #[cfg(not(target_feature = "sse2"))]
    let _ = ptr;
}

#[inline]
pub fn read_rdtsc() -> u64 {
    let lo: u32;
    let hi: u32;
    // SAFETY: Unprivileged `rdtsc` instruction.
    unsafe {
        core::arch::asm!(
            "rdtsc",
            out("eax") lo,
            out("edx") hi,
            options(nomem, nostack, preserves_flags)
        );
    }
    (u64::from(hi) << 32) | u64::from(lo)
}

#[cfg(all(
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vnni"
))]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn ternary_2bit_row_avx512_vnni(row_w: &[u8], x: &[i8], cols: usize) -> i32 {
    use core::arch::x86_64::*;
    let full = cols / 64;
    let mut sum = unsafe {
        let mut acc = _mm512_setzero_si512();
        let ones = _mm512_set1_epi8(1);
        let mut sum_x = _mm512_setzero_si512();
        for blk in 0..full {
            let p = row_w.as_ptr().add(blk * 16);
            let xp = x.as_ptr().add(blk * 64);
            prefetch_l1_x86(p.add(64));
            let vx = _mm512_loadu_si512(xp.cast::<__m512i>());
            let mut w_u8 = [0u8; 64];
            let b16 = core::slice::from_raw_parts(p, 16);
            for (bi, &byte) in b16.iter().enumerate() {
                for k in 0..4 {
                    let c = (byte >> (k * 2)) & 3;
                    w_u8[bi * 4 + k] = (i8::from(c == 2) - i8::from(c == 0) + 1) as u8;
                }
            }
            let vw = _mm512_loadu_si512(w_u8.as_ptr().cast::<__m512i>());
            acc = _mm512_dpbusd_epi32(acc, vw, vx);
            sum_x = _mm512_dpbusd_epi32(sum_x, ones, vx);
        }
        _mm512_reduce_add_epi32(_mm512_sub_epi32(acc, sum_x))
    };
    for c in (full * 64)..cols {
        let code = (row_w[c >> 2] >> ((c & 3) * 2)) & 3;
        sum += (i32::from(code == 2) - i32::from(code == 0)) * (x[c] as i32);
    }
    sum
}

#[cfg(all(
    target_feature = "avx2",
    not(all(
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vnni"
    ))
))]
#[target_feature(enable = "avx2")]
unsafe fn ternary_2bit_row_avx2(row_w: &[u8], x: &[i8], cols: usize) -> i32 {
    use core::arch::x86_64::*;
    let full = cols / 32;
    let mut sum = unsafe {
        let ones = _mm256_set1_epi16(1);
        let m3 = _mm_set1_epi8(3);
        let lut = _mm256_setr_epi8(
            -1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            -1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        );
        let mut acc = _mm256_setzero_si256();

        for blk in 0..full {
            let p = row_w.as_ptr().add(blk * 8);
            let xp = x.as_ptr().add(blk * 32);
            prefetch_l1_x86(p.add(64));
            let by = _mm_loadl_epi64(p.cast::<__m128i>());
            let p0 = _mm_and_si128(by, m3);
            let p1 = _mm_and_si128(_mm_srli_epi16(by, 2), m3);
            let p2 = _mm_and_si128(_mm_srli_epi16(by, 4), m3);
            let p3 = _mm_and_si128(_mm_srli_epi16(by, 6), m3);
            let lo16 = _mm_unpacklo_epi8(p0, p1);
            let hi16 = _mm_unpacklo_epi8(p2, p3);
            let codes =
                _mm256_set_m128i(_mm_unpackhi_epi16(lo16, hi16), _mm_unpacklo_epi16(lo16, hi16));
            let w = _mm256_shuffle_epi8(lut, codes);
            let xv = _mm256_loadu_si256(xp.cast::<__m256i>());
            let aw = _mm256_sign_epi8(w, w);
            let sx = _mm256_sign_epi8(xv, w);
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones));
        }
        let hi = _mm256_extracti128_si256(acc, 1);
        let lo = _mm256_castsi256_si128(acc);
        let s128 = _mm_add_epi32(lo, hi);
        let s64 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
        let s32 = _mm_add_epi32(s64, _mm_srli_si128(s64, 4));
        _mm_cvtsi128_si32(s32)
    };
    for c in (full * 32)..cols {
        let code = (row_w[c >> 2] >> ((c & 3) * 2)) & 3;
        sum += (i32::from(code == 2) - i32::from(code == 0)) * (x[c] as i32);
    }
    sum
}

pub fn ternary_2bit_gemv_x86(
    w_packed: &[u8],
    x: &[i8],
    y_out: &mut [i32],
    rows: usize,
    cols: usize,
) {
    let stride = cols.div_ceil(4);
    assert!(y_out.len() >= rows && x.len() >= cols && w_packed.len() >= rows * stride);
    for r in 0..rows {
        let row_w = &w_packed[r * stride..(r + 1) * stride];
        #[cfg(all(
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "avx512vnni"
        ))]
        {
            y_out[r] = unsafe { ternary_2bit_row_avx512_vnni(row_w, x, cols) };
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
            y_out[r] = unsafe { ternary_2bit_row_avx2(row_w, x, cols) };
        }
        #[cfg(not(target_feature = "avx2"))]
        {
            y_out[r] = kolibry_core::ternary_2bit_dot_scalar(row_w, x, cols);
        }
    }
}

#[cfg(any(target_feature = "avx2", target_feature = "avx512vnni"))]
pub fn int2_g32_block_dot_x86(block: &[u8; 32], q: &[u8; 4], x: &[i8; 128]) -> i32 {
    let _ = X2_LEVELS;
    kolibry_core::int2_g32_block_dot_i8(block, q, x)
}
