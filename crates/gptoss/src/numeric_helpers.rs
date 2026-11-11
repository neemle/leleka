//! Half-precision conversion, Q8_0 row dequantization and argmax.

#[allow(unused_imports)]
use super::*;

pub(super) fn f32_to_half_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = bits & 0x7f_ffff;
    if exp >= 31 {
        return sign | 0x7bff;
    }
    if exp <= 0 {
        // half-precision subnormal: shift the mantissa (with its implicit one) into place, rounding to nearest
        if exp < -10 {
            return sign;
        }
        let m = mant | 0x80_0000;
        let shift = (14 - exp) as u32;
        let mut h = m >> shift;
        if (m >> (shift - 1)) & 1 == 1 {
            h += 1;
        }
        return sign | h as u16;
    }
    let mut h = ((exp as u32) << 10) | (mant >> 13);
    if mant & 0x1000 != 0 {
        h += 1;
    }
    sign | h as u16
}

pub(super) fn half_to_f32(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0f32 } else { 1.0 };
    let exp = i32::from((bits >> 10) & 0x1F);
    let man = f32::from(bits & 0x3FF);
    match exp {
        0 => sign * man * 2f32.powi(-24),
        31 => {
            if man == 0.0 {
                sign * f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => sign * (1.0 + man / 1024.0) * 2f32.powi(exp - 15),
    }
}

/// Dequantize one Q8_0 row into `out`.
pub(super) fn dequantize_q8_0_row(row: &[u8], out: &mut [f32]) {
    for (block, o) in row
        .as_chunks::<Q8_0_BYTES>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<BLOCK>().0.iter_mut())
    {
        let d = half_to_f32(u16::from_le_bytes([block[0], block[1]]));
        for (slot, q) in o.iter_mut().zip(&block[2..]) {
            *slot = f32::from(*q as i8) * d;
        }
    }
}

/// Greedy choice: the first index holding the largest value.
pub(super) fn argmax(values: &[f32]) -> usize {
    let mut best = 0usize;
    for (i, l) in values.iter().enumerate() {
        if *l > values[best] {
            best = i;
        }
    }
    best
}
