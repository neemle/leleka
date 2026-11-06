//! The fp16 conversions of `include/strata/kernels/f16_bits.hpp`, written out as bits (literal port).
//!
//! Round-to-nearest-even f32 -> fp16 with explicit subnormal and overflow regimes; the reverse conversion
//! is exact. The Original uses these instead of `__float2half` in every KV kernel.

/// The fp16 subnormal regime (`exp <= 0` after rebiasing): flush to signed zero below the smallest subnormal,
/// else shift the mantissa with its implicit bit and round to nearest even.
fn f16_subnormal(sign: u32, mut man: u32, exp: i32) -> u16 {
    if exp < -10 {
        return sign as u16;
    }
    man |= 0x80_0000;
    let sh = (14 - exp) as u32;
    let mut h = (man >> sh) & 0x3FF;
    let rem = man & ((1u32 << sh) - 1);
    if rem > (1u32 << (sh - 1)) || (rem == (1u32 << (sh - 1)) && (h & 1) != 0) {
        h += 1;
    }
    (sign | h) as u16
}

/// Round-to-nearest-even f32 -> fp16, returned as raw bits.
pub fn f16_from_f32(f: f32) -> u16 {
    let x = f.to_bits();
    let sign = (x >> 16) & 0x8000;
    let rawexp = (x >> 23) & 0xFF;
    let exp = rawexp as i32 - 127 + 15;
    let man = x & 0x7F_FFFF;
    // inf / NaN stay inf / NaN; a finite value too large for fp16 saturates to inf
    if rawexp == 0xFF {
        return (sign | 0x7C00 | if man != 0 { 0x200 } else { 0 }) as u16;
    }
    if exp >= 31 {
        return (sign | 0x7C00) as u16;
    }
    if exp <= 0 {
        return f16_subnormal(sign, man, exp);
    }
    let mut h = (sign | ((exp as u32) << 10) | (man >> 13)) as u16;
    let rem = man & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && (h & 1) != 0) {
        h = h.wrapping_add(1); // the carry may bump the exponent
    }
    h
}

/// Exact fp16 bits -> f32 (every one of the 65,536 inputs maps to an exactly representable value).
pub fn f32_from_f16(h: u16) -> f32 {
    let sign = (u32::from(h) & 0x8000) << 16;
    let ex = (u32::from(h) >> 10) & 0x1F;
    let man = u32::from(h) & 0x3FF;
    let out = if ex == 0 {
        if man == 0 {
            sign
        } else {
            let mut m = man;
            let mut s = 0u32;
            while (m & 0x400) == 0 {
                m <<= 1;
                s += 1;
            }
            sign | ((113 - s) << 23) | ((m & 0x3FF) << 13)
        }
    } else if ex == 31 {
        sign | 0x7F80_0000 | (man << 13)
    } else {
        sign | ((ex + 112) << 23) | (man << 13)
    };
    f32::from_bits(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_round_trip_for_every_finite_half() {
        for h in 0..=u16::MAX {
            let f = f32_from_f16(h);
            if f.is_nan() {
                assert_eq!(h & 0x7C00, 0x7C00);
                continue;
            }
            assert_eq!(f16_from_f32(f), h, "{h:#06x}");
        }
    }

    #[test]
    fn documented_regimes() {
        assert_eq!(f16_from_f32(1.0), 0x3C00);
        assert_eq!(f16_from_f32(1e30), 0x7C00); // finite overflow saturates to inf, not NaN
        assert_eq!(f16_from_f32(-1e30), 0xFC00);
        assert_eq!(f16_from_f32(f32::INFINITY), 0x7C00);
        assert_eq!(f16_from_f32(f32::NAN) & 0x7C00, 0x7C00);
        assert_ne!(f16_from_f32(f32::NAN) & 0x3FF, 0);
        assert_eq!(f32_from_f16(0x0001), 2.0f32.powi(-24)); // subnormals are not flushed
        assert_eq!(f16_from_f32(2.0f32.powi(-26)), 0); // underflow to zero
        assert_eq!(f16_from_f32(-0.0), 0x8000);
        // ties to even at the subnormal boundary and in the normal range
        assert_eq!(f16_from_f32(f32::from_bits(0x3F80_1000)), 0x3C00); // 1 + 2^-11 -> tie, even
        assert_eq!(f16_from_f32(f32::from_bits(0x3F80_3000)), 0x3C02); // 1 + 3*2^-11 -> tie, odd up
    }
}
