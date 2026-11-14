//! Scalar block dequantizers of the K-quant (Q2_K to Q6_K) and ternary (TQ1, TQ2) formats, used as the exact
//! float oracle of the benchmark; each follows the pinned GGML to_float code, apart from quantized dot accumulation.
use super::{h, k4, six};
use crate::rust_ggml::Kind;
pub(super) fn block(kind: Kind, x: &[u8], y: &mut [f32]) {
    match kind {
        Kind::Q2K => q2k(x, y),
        Kind::Q3K => q3k(x, y),
        Kind::Q4K | Kind::Q5K => q45k(kind, x, y),
        Kind::Q6K => q6k(x, y),
        Kind::Tq1 => tq1(x, y),
        Kind::Tq2 => tq2(x, y),
        _ => unreachable!(),
    }
}
fn q2k(x: &[u8], y: &mut [f32]) {
    let d = h(x, 80);
    let m = h(x, 82);
    for j in 0..256 {
        let sc = x[j / 16];
        let q = (x[16 + j / 128 * 32 + j % 32] >> (2 * (j % 128 / 32))) & 3;
        y[j] = (d * (sc & 15) as f32) * q as f32 - m * (sc >> 4) as f32;
    }
}
fn q3k(x: &[u8], y: &mut [f32]) {
    let d = h(x, 108);
    let sc = six(&x[96..108]);
    for j in 0..256 {
        let q = ((x[32 + j / 128 * 32 + j % 32] >> (2 * (j % 128 / 32))) & 3) as i32
            - if x[j % 32] & (1 << (j / 32)) != 0 { 0 } else { 4 };
        y[j] = (d * sc[j / 16] as f32) * q as f32;
    }
}
fn q45k(kind: Kind, x: &[u8], y: &mut [f32]) {
    let d = h(x, 0);
    let m = h(x, 2);
    let qstart = if kind == Kind::Q4K { 16 } else { 48 };
    for j in 0..256 {
        let k = j / 32;
        let (s, min) = k4(&x[4..16], k);
        let mut v = ((x[qstart + k / 2 * 32 + j % 32] >> (4 * (k % 2))) & 15) as i32;
        if kind == Kind::Q5K {
            v += (((x[16 + j % 32] >> k) & 1) as i32) << 4;
        }
        y[j] = (d * s as f32) * v as f32 - m * min as f32;
    }
}
fn q6k(x: &[u8], y: &mut [f32]) {
    let d = h(x, 208);
    for j in 0..256 {
        let k = j % 128 / 32;
        let v = ((x[j / 128 * 64 + if k % 2 == 1 { 32 } else { 0 } + j % 32] >> (if k >= 2 { 4 } else { 0 })) & 15)
            | (((x[128 + j / 128 * 32 + j % 32] >> (k * 2)) & 3) << 4);
        y[j] = d * x[192 + j / 16] as i8 as f32 * (v as i32 - 32) as f32;
    }
}
fn tq_digit(byte: u8, power: u8, d: f32) -> f32 {
    (((byte.wrapping_mul(power) as u16 * 3) >> 8) as i16 - 1) as f32 * d
}
fn tq1(x: &[u8], y: &mut [f32]) {
    let d = h(x, 52);
    let powers = [1u8, 3, 9, 27, 81];
    for k in 0..5 {
        for j in 0..32 {
            y[k * 32 + j] = tq_digit(x[j], powers[k], d);
        }
        for j in 0..16 {
            y[160 + k * 16 + j] = tq_digit(x[32 + j], powers[k], d);
        }
    }
    for k in 0..4 {
        for j in 0..4 {
            y[240 + k * 4 + j] = tq_digit(x[48 + j], powers[k], d);
        }
    }
}
fn tq2(x: &[u8], y: &mut [f32]) {
    let d = h(x, 64);
    for j in 0..256 {
        let q = ((x[j / 128 * 32 + j % 32] >> (2 * (j % 128 / 32))) & 3) as i8;
        y[j] = (q - 1) as f32 * d;
    }
}
