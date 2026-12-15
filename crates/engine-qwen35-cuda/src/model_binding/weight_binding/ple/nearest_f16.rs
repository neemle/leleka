//! The conversion of a BF16 PLE convolution word to the F16 word its kernel reads.

/// The nearest F16 word of a BF16 word, ties to even; `None` for a value that is not finite or too large.
/// A BF16 mantissa fits F16, so only values below F16's normal range lose bits.
pub(super) fn nearest_f16(word: u16) -> Option<u16> {
    let sign = word & 0x8000;
    let exponent = i32::from((word >> 7) & 0xff);
    if exponent >= 113 {
        // at least 2^-14: a normal F16 value
        let biased = exponent - 112;
        return (biased < 31).then_some(sign | ((biased as u16) << 10) | ((word & 0x7f) << 3));
    }
    let significand = u32::from(word & 0x7f) | if exponent == 0 { 0 } else { 0x80 };
    // the subnormal F16 unit is 2^-24
    Some(sign | in_units(significand, 110 - exponent.max(1)))
}

/// `significand >> shift` (a negative shift is a left shift), rounded to nearest, ties to even.
fn in_units(significand: u32, shift: i32) -> u16 {
    if shift <= 0 {
        return (significand << -shift) as u16;
    }
    if shift > 31 {
        return 0;
    }
    let (quotient, half) = (significand >> shift, 1u32 << (shift - 1));
    let rest = significand & ((1u32 << shift) - 1);
    let up = rest > half || (rest == half && quotient & 1 == 1);
    (quotient + u32::from(up)) as u16
}

#[cfg(test)]
mod tests {
    use super::nearest_f16;

    #[test]
    fn every_bf16_word_becomes_the_nearest_f16_value_or_is_refused() {
        for word in 0..=u16::MAX {
            let value = f32::from_bits(u32::from(word) << 16);
            let Some(half) = nearest_f16(word) else {
                assert!(!value.is_finite() || value.abs() >= 65536.0, "{word:#06x}");
                continue;
            };
            let got = leleka_quant_core::f16_bits_to_f32(half);
            if value.abs() >= f32::powi(2.0, -14) {
                assert_eq!(got.to_bits(), value.to_bits(), "{word:#06x}");
            } else {
                assert!((got - value).abs() <= f32::powi(2.0, -25), "{word:#06x}");
            }
        }
    }
}
