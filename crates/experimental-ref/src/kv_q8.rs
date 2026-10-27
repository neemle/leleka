//! INT8 KV storage (`include/strata/kernels/kv_q8.hpp`, `src/kernels/cuda/kv_q8.cu`): the Original's
//! production format and the building block of the experimental K8V4 hybrid and keyless (V-only) caches.
//!
//! One fp16 scale per 64 values: `scale = fp16(max|x| / 127)`, `code = clamp(rint(x / scale), -127, 127)`
//! (round-half-even), quantized against the *stored* (fp16-rounded) scale. A gather dequantizes to
//! `fp16(code * scale)`; the fused decode attention reads `code * scale` unrounded.

use crate::f16::{f16_from_f32, f32_from_f16};

pub const KV_Q8_GROUP: usize = 64;

/// One 64-value group: `(codes, scale bits)`.
pub fn quantize_group(x: &[f32; KV_Q8_GROUP]) -> ([i8; KV_Q8_GROUP], u16) {
    // fmaxf ignores a NaN operand, as Rust's f32::max does.
    let amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let sbits = f16_from_f32(amax / 127.0);
    let sf = f32_from_f16(sbits);
    let mut codes = [0i8; KV_Q8_GROUP];
    if sf > 0.0 {
        for (c, v) in codes.iter_mut().zip(x) {
            // __float2int_rn: round to nearest even, saturating, NaN -> 0.
            let q = (*v / sf).round_ties_even() as i32;
            *c = q.clamp(-127, 127) as i8;
        }
    }
    (codes, sbits)
}

/// One KV head (`head_dim` a multiple of 64): codes and `head_dim / 64` scale bit patterns.
pub fn quantize_head(x: &[f32]) -> (Vec<i8>, Vec<u16>) {
    assert!(x.len().is_multiple_of(KV_Q8_GROUP));
    let mut codes = Vec::with_capacity(x.len());
    let mut scales = Vec::with_capacity(x.len() / KV_Q8_GROUP);
    for g in x.chunks_exact(KV_Q8_GROUP) {
        let (c, s) = quantize_group(g.try_into().expect("group"));
        codes.extend_from_slice(&c);
        scales.push(s);
    }
    (codes, scales)
}

/// `kv_gather_q8_kernel` output element: `fp16(code * scale)` as bits.
pub fn gather_bits(code: i8, scale_bits: u16) -> u16 {
    f16_from_f32(f32::from(code) * f32_from_f16(scale_bits))
}

/// `load8_q8` of the fused decode attention: `code * scale`, not rounded to fp16.
pub fn dequant(code: i8, scale_bits: u16) -> f32 {
    f32::from(code) * f32_from_f16(scale_bits)
}

/// Bytes per cell (one token, one layer): K and V codes plus their scales (`kv_q8_bytes_per_cell`).
pub const fn bytes_per_cell(n_head_kv: usize, head_dim: usize) -> u64 {
    (n_head_kv * head_dim * 2 + n_head_kv * (head_dim / KV_Q8_GROUP) * 2 * 2) as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn real_geometry_is_1056_bytes_per_cell() {
        assert_eq!(bytes_per_cell(2, 256), 1056);
    }

    #[test]
    fn codes_are_symmetric_and_the_extreme_is_127() {
        let mut x = [0.0f32; 64];
        for (i, v) in x.iter_mut().enumerate() {
            *v = (i as f32 - 31.5) * 0.37;
        }
        let (codes, sbits) = quantize_group(&x);
        let amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let peak = x.iter().position(|v| v.abs() == amax).unwrap();
        assert_eq!(codes[peak].unsigned_abs(), 127);
        assert!(codes.iter().all(|c| *c != i8::MIN));
        let sf = f32_from_f16(sbits);
        for (c, v) in codes.iter().zip(&x) {
            assert!((f32::from(*c) * sf - v).abs() <= sf * 0.5 + 1e-6);
        }
    }

    #[test]
    fn zero_group_stays_zero_with_a_zero_scale() {
        let (codes, s) = quantize_group(&[0.0; 64]);
        assert_eq!(s, 0);
        assert!(codes.iter().all(|c| *c == 0));
    }

    #[test]
    fn ties_round_to_even() {
        // scale = fp16(127 / 127) = 1.0: 2.5 -> 2, 3.5 -> 4, -2.5 -> -2
        let mut x = [0.0f32; 64];
        x[0] = 127.0;
        x[1] = 2.5;
        x[2] = 3.5;
        x[3] = -2.5;
        let (codes, s) = quantize_group(&x);
        assert_eq!(f32_from_f16(s), 1.0);
        assert_eq!((codes[1], codes[2], codes[3]), (2, 4, -2));
    }
}
