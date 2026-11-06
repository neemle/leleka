//! Block dequantizers of the float, legacy 32-element, FP4 and ternary formats.

use super::*;

pub(super) fn dequant_float(kind: Kind, x: &[u8], y: &mut [f32]) {
    match kind {
        Kind::F32 => y[0] = f32::from_le_bytes(x.try_into().unwrap()),
        Kind::F16 => y[0] = h(x, 0),
        _ => y[0] = f32::from_bits((u16at(x, 0) as u32) << 16),
    }
}
fn dequant_q1(x: &[u8], y: &mut [f32]) {
    let d = h(x, 0);
    let negative = -d;
    for j in 0..128 {
        y[j] = if x[2 + j / 8] & (1 << (j % 8)) != 0 { d } else { negative };
    }
}
fn dequant_q2(x: &[u8], y: &mut [f32]) {
    let d = h(x, 0);
    for j in 0..64 {
        y[j] = (((x[2 + j / 4] >> (2 * (j % 4))) & 3) as i32 - 1) as f32 * d;
    }
}
fn dequant_q8(x: &[u8], y: &mut [f32]) {
    let d = h(x, 0);
    for j in 0..32 {
        y[j] = x[j + 2] as i8 as f32 * d;
    }
}
/// Q4_0, Q4_1, Q5_0 and Q5_1: 16 packed bytes of low nibbles, plus a 32-bit word of high bits for the 5-bit formats.
fn dequant_q45(kind: Kind, x: &[u8], y: &mut [f32]) {
    let d = h(x, 0);
    let min = if matches!(kind, Kind::Q4One | Kind::Q5One) { h(x, 2) } else { 0.0 };
    let head = match kind {
        Kind::Q4Zero => 2,
        Kind::Q4One => 4,
        Kind::Q5Zero => 6,
        _ => 8,
    };
    let high = if matches!(kind, Kind::Q5Zero | Kind::Q5One) { u32at(x, head - 4) } else { 0 };
    for j in 0..16 {
        let low = x[head + j];
        let a = (low & 15) as i32 | ((((high >> j) & 1) as i32) << 4);
        let c = (low >> 4) as i32 | ((((high >> (j + 16)) & 1) as i32) << 4);
        if matches!(kind, Kind::Q4One | Kind::Q5One) {
            y[j] = a as f32 * d + min;
            y[j + 16] = c as f32 * d + min;
        } else {
            let center = if kind == Kind::Q4Zero { 8 } else { 16 };
            y[j] = (a - center) as f32 * d;
            y[j + 16] = (c - center) as f32 * d;
        }
    }
}
pub(super) fn dequant_legacy(kind: Kind, x: &[u8], y: &mut [f32]) {
    match kind {
        Kind::Q1Zero => dequant_q1(x, y),
        Kind::Q2Zero => dequant_q2(x, y),
        Kind::Q8Zero => dequant_q8(x, y),
        _ => dequant_q45(kind, x, y),
    }
}
fn dequant_mxfp4(x: &[u8], y: &mut [f32]) {
    let d = e8_half(x[0]);
    for j in 0..16 {
        y[j] = FP4[(x[1 + j] & 15) as usize] as f32 * d;
        y[j + 16] = FP4[(x[1 + j] >> 4) as usize] as f32 * d;
    }
}
fn dequant_nvfp4(x: &[u8], y: &mut [f32]) {
    for k in 0..4 {
        let d = ue4(x[k]);
        for j in 0..8 {
            let v = x[4 + k / 2 * 16 + j + k % 2 * 8];
            y[k * 16 + j] = FP4[(v & 15) as usize] as f32 * d;
            y[k * 16 + j + 8] = FP4[(v >> 4) as usize] as f32 * d;
        }
    }
}
pub(super) fn dequant_fp4(kind: Kind, x: &[u8], y: &mut [f32]) {
    match kind {
        Kind::MxFp4 => dequant_mxfp4(x, y),
        _ => dequant_nvfp4(x, y),
    }
}
/// One ternary value of TQ1_0: the base-3 digit selected by `power` of byte `byte`.
fn trit(byte: u8, power: u8) -> i16 {
    ((byte.wrapping_mul(power) as u16 * 3) >> 8) as i16 - 1
}
fn dequant_tq1(x: &[u8], y: &mut [f32]) {
    let d = h(x, 52);
    let powers = [1u8, 3, 9, 27, 81];
    for k in 0..5 {
        for j in 0..32 {
            y[k * 32 + j] = trit(x[j], powers[k]) as f32 * d;
        }
        for j in 0..16 {
            y[160 + k * 16 + j] = trit(x[32 + j], powers[k]) as f32 * d;
        }
    }
    for k in 0..4 {
        for j in 0..4 {
            y[240 + k * 4 + j] = trit(x[48 + j], powers[k]) as f32 * d;
        }
    }
}
fn dequant_tq2(x: &[u8], y: &mut [f32]) {
    let d = h(x, 64);
    for j in 0..256 {
        let q = ((x[j / 128 * 32 + j % 32] >> (2 * (j % 128 / 32))) & 3) as i8;
        y[j] = (q - 1) as f32 * d;
    }
}
pub(super) fn dequant_ternary(kind: Kind, x: &[u8], y: &mut [f32]) {
    match kind {
        Kind::Tq1 => dequant_tq1(x, y),
        _ => dequant_tq2(x, y),
    }
}
