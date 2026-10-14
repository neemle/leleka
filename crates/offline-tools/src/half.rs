//! IEEE binary16 helpers (`f16` is unstable in Rust 1.99).

/// `numpy.float32.astype(float16)`: round to nearest even, overflow to infinity, NaN stays NaN.
pub fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32;
    let mantissa = bits & 0x7f_ffff;
    if exponent == 255 {
        return sign | 0x7c00 | if mantissa == 0 { 0 } else { 0x0200 };
    }
    let half_exponent = exponent - 127 + 15;
    if half_exponent >= 31 {
        return sign | 0x7c00;
    }
    if half_exponent <= 0 {
        if half_exponent < -10 {
            return sign;
        }
        let significand = mantissa | 0x80_0000;
        let shift = (14 - half_exponent) as u32;
        let rounded =
            (significand + ((1u32 << (shift - 1)) - 1) + ((significand >> shift) & 1)) >> shift;
        return sign | rounded as u16;
    }
    let rounded = mantissa + 0x0fff + ((mantissa >> 13) & 1);
    if rounded & 0x80_0000 != 0 {
        return sign | (((half_exponent + 1) as u16) << 10);
    }
    sign | ((half_exponent as u16) << 10) | ((rounded >> 13) as u16)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The same numpy/gguf-py vectors the native packer is checked against.
    #[test]
    fn matches_numpy_on_the_committed_vectors() {
        let vectors =
            include_bytes!("../../../control-plane/tests/fixtures/offline/f16_bf16_vectors.golden");
        for record in vectors.as_chunks::<8>().0 {
            let bits = u32::from_le_bytes(record[0..4].try_into().unwrap());
            let f16 = u16::from_le_bytes(record[4..6].try_into().unwrap());
            let value = f32::from_bits(bits);
            if value.is_finite() {
                assert_eq!(f32_to_f16_bits(value), f16, "{bits:#010x}");
            }
        }
    }
}
