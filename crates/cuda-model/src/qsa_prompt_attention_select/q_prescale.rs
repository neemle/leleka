//! Host model of the q pre-scale and FP16 hi/lo split the prompt attention kernels apply, with exact
//! binary16 rounding and conversion helpers (round to nearest even), so tests can reproduce the kernel numerics.


/// The q pre-scale the kernels apply before the hi/lo FP16 split (exact, power of two): returns `(qe, qup,
/// qdown)` where `qm < 2^qe`, `qup = 2^(14-qe)`, `qdown = scale_log2 * 2^(qe-14)`; an all-zero q gives `qe = 0`.
pub fn q_prescale(qm: f32, scale_log2: f32) -> (i32, f32, f32) {
    let mut qe = 0i32;
    if qm > 0.0 {
        // frexpf: qm = m * 2^qe with m in [0.5, 1)
        let bits = qm.to_bits();
        let exp = ((bits >> 23) & 0xff) as i32;
        if exp == 0 {
            // subnormal: normalise through f64
            let mut e = 0i32;
            let mut x = f64::from(qm);
            while x < 0.5 {
                x *= 2.0;
                e -= 1;
            }
            qe = e;
        } else {
            qe = exp - 126;
        }
    }
    let qup = pow2f(14 - qe);
    let qdown = scale_log2 * pow2f(qe - 14);
    (qe, qup, qdown)
}
pub(super) fn pow2f(e: i32) -> f32 {
    (e as f64).exp2() as f32
}

/// Split of a float into the FP16 `hi` (round to nearest even) and the FP16 `lo = x - hi`, both returned as f32
/// values of their FP16 roundings: the kernels' two-MMA `q` / `p` decomposition.
pub fn f16_hi_lo(x: f32) -> (f32, f32) {
    let hi = f16_round(x);
    (hi, f16_round(x - hi))
}
/// Round-to-nearest-even binary16 rounding of a finite f32, returned as f32 (no overflow handling beyond
/// saturation to infinity, as `__float2half_rn`).
pub fn f16_round(x: f32) -> f32 {
    f16_to_f32(f32_to_f16(x))
}
pub fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        return sign | f16_subnormal(e, mant);
    }
    let half = ((e as u32) << 10) | (mant >> 13);
    let rem = mant & 0x1fff;
    sign | round_half_even(half, rem, 0x1000) as u16
}
/// The binary16 bits below the sign of a value under the normal range (`e` is the rebiased exponent, `e <= 0`).
fn f16_subnormal(e: i32, mant: u32) -> u16 {
    if e < -10 {
        return 0;
    }
    let m = mant | 0x0080_0000;
    let shift = (14 - e) as u32;
    let half = m >> shift;
    let rem = m & ((1 << shift) - 1);
    round_half_even(half, rem, 1 << (shift - 1)) as u16
}
/// `half` rounded up when the dropped bits `rem` pass `halfway`, or sit on it with an odd `half`.
fn round_half_even(half: u32, rem: u32, halfway: u32) -> u32 {
    if rem > halfway || (rem == halfway && (half & 1) == 1) { half + 1 } else { half }
}
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = u32::from((h >> 10) & 0x1f);
    let mant = u32::from(h & 0x03ff);
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut e = 113u32;
            let mut m = mant;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 0x1f {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}
