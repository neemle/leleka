//! Block dequantizers of the 256-element K formats (Q2_K to Q6_K).

use super::*;

fn dequant_q2k(x: &[u8], y: &mut [f32]) {
    let d = h(x, 80);
    let m = h(x, 82);
    for j in 0..256 {
        let sc = x[j / 16];
        let q = (x[16 + j / 128 * 32 + j % 32] >> (2 * (j % 128 / 32))) & 3;
        y[j] = (d * (sc & 15) as f32) * q as f32 - m * (sc >> 4) as f32;
    }
}
fn dequant_q3k(x: &[u8], y: &mut [f32]) {
    let d = h(x, 108);
    let sc = six(&x[96..108]);
    for j in 0..256 {
        let q = ((x[32 + j / 128 * 32 + j % 32] >> (2 * (j % 128 / 32))) & 3) as i32
            - if x[j % 32] & (1 << (j / 32)) != 0 { 0 } else { 4 };
        y[j] = (d * sc[j / 16] as f32) * q as f32;
    }
}
fn dequant_q45k(kind: Kind, x: &[u8], y: &mut [f32]) {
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
fn dequant_q6k(x: &[u8], y: &mut [f32]) {
    let d = h(x, 208);
    for j in 0..256 {
        let k = j % 128 / 32;
        let low = (x[j / 128 * 64 + if k % 2 == 1 { 32 } else { 0 } + j % 32] >> (if k >= 2 { 4 } else { 0 })) & 15;
        let v = low | (((x[128 + j / 128 * 32 + j % 32] >> (k * 2)) & 3) << 4);
        y[j] = d * x[192 + j / 16] as i8 as f32 * (v as i32 - 32) as f32;
    }
}
pub(super) fn dequant_k(kind: Kind, x: &[u8], y: &mut [f32]) {
    match kind {
        Kind::Q2K => dequant_q2k(x, y),
        Kind::Q3K => dequant_q3k(x, y),
        Kind::Q4K | Kind::Q5K => dequant_q45k(kind, x, y),
        _ => dequant_q6k(x, y),
    }
}
