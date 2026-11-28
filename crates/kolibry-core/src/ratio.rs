//! Exact coprime rational arithmetic, Stein binary GCD, Q15.16 fixed-point helpers,
//! and pure-integer IEEE-754 `binary16` conversion without floating-point instructions.

/// Fixed-point 1.0 in Q15.16 format (`1 << 16 = 65536`).
pub const Q16_ONE: i32 = 1 << 16;

/// Exact coprime signed/unsigned rational number `p / q` (`q > 0`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Ratio {
    pub p: i64,
    pub q: u64,
}

impl Ratio {
    pub const ZERO: Self = Self { p: 0, q: 1 };
    pub const ONE: Self = Self { p: 1, q: 1 };

    /// Construct canonical coprime `p / q` (`q == 0` saturates to `ZERO`).
    #[inline]
    pub const fn new(p: i64, q: u64) -> Self {
        if q == 0 || p == 0 {
            return Self::ZERO;
        }
        let g = gcd_binary_u64(p.unsigned_abs(), q);
        Self {
            p: (p / (g as i64)),
            q: q / g,
        }
    }

    /// Construct canonical coprime unsigned `num / den`, clamping `num` into `i64`.
    #[inline]
    pub const fn from_u128(num: u128, den: u128) -> Self {
        if num == 0 || den == 0 {
            return Self::ZERO;
        }
        let g = gcd_binary_u128(num, den);
        let rn = num / g;
        let rd = den / g;
        let p = if rn > i64::MAX as u128 {
            i64::MAX
        } else {
            rn as i64
        };
        let q = if rd > u64::MAX as u128 {
            u64::MAX
        } else {
            rd as u64
        };
        Self::new(p, q)
    }

    /// Convert rational to Q15.16 with rounding to nearest.
    #[inline]
    pub const fn to_q16(self) -> i32 {
        if self.p == 0 || self.q == 0 {
            return 0;
        }
        let num = (self.p as i128) * (Q16_ONE as i128);
        let den = self.q as i128;
        let rounded = if num >= 0 {
            (num + (den >> 1)) / den
        } else {
            (num - (den >> 1)) / den
        };
        if rounded > i32::MAX as i128 {
            i32::MAX
        } else if rounded < i32::MIN as i128 {
            i32::MIN
        } else {
            rounded as i32
        }
    }
}

/// Pure-integer Stein binary GCD (`u64`), division-free on normalized inputs.
#[inline]
pub const fn gcd_binary_u64(mut u: u64, mut v: u64) -> u64 {
    if u == 0 {
        return v;
    }
    if v == 0 {
        return u;
    }
    let shift = (u | v).trailing_zeros();
    u >>= u.trailing_zeros();
    loop {
        v >>= v.trailing_zeros();
        if u > v {
            core::mem::swap(&mut u, &mut v);
        }
        v -= u;
        if v == 0 {
            break;
        }
    }
    u << shift
}

/// Pure-integer Stein binary GCD (`u128`).
#[inline]
pub const fn gcd_binary_u128(mut u: u128, mut v: u128) -> u128 {
    if u == 0 {
        return v;
    }
    if v == 0 {
        return u;
    }
    let shift = (u | v).trailing_zeros();
    u >>= u.trailing_zeros();
    loop {
        v >>= v.trailing_zeros();
        if u > v {
            core::mem::swap(&mut u, &mut v);
        }
        v -= u;
        if v == 0 {
            break;
        }
    }
    u << shift
}

/// Deterministic 64-bit SplitMix64 mixing function (`u64 -> u64`).
#[inline]
pub const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Pure-integer floor square root (`u64 -> u64`).
#[inline]
pub const fn isqrt_u64(n: u64) -> u64 {
    if n < 2 {
        return n;
    }
    let mut op = n;
    let mut res = 0u64;
    let mut one = 1u64 << ((63 - n.leading_zeros()) & !1);
    while one != 0 {
        if op >= res + one {
            op -= res + one;
            res += one << 1;
        }
        res >>= 1;
        one >>= 2;
    }
    res
}

/// Convert IEEE-754 `binary16` raw bits (`u16`) into Q15.16 fixed-point `i32`
/// without executing any floating-point instructions.
#[inline]
pub const fn f16_bits_to_q16(bits: u16) -> i32 {
    let sign = (bits >> 15) & 1;
    let exp = ((bits >> 10) & 0x1F) as i32;
    let frac = (bits & 0x03FF) as i64;
    if exp == 31 {
        if frac != 0 {
            return 0; // NaN -> 0
        }
        return if sign != 0 { i32::MIN } else { i32::MAX };
    }
    let mag: i64 = if exp == 0 {
        if frac == 0 {
            return 0;
        }
        // Subnormal: value = frac * 2^-24; Q16 = frac * 2^-8.
        (frac + 128) >> 8
    } else {
        let mant = 1024i64 + frac; // value = mant * 2^(exp - 25); Q16 = mant * 2^(exp - 9)
        let shift = exp - 9;
        if shift >= 0 {
            if shift >= 22 {
                i32::MAX as i64
            } else {
                mant << shift
            }
        } else {
            let r = (-shift) as u32;
            if r >= 12 {
                0
            } else {
                (mant + (1i64 << (r - 1))) >> r
            }
        }
    };
    let clamped = if mag > i32::MAX as i64 {
        i32::MAX
    } else {
        mag as i32
    };
    if sign != 0 {
        clamped.saturating_neg()
    } else {
        clamped
    }
}
