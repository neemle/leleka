//! Moved out of the parent module by STRA-338: fn swiglu_oai_scalar, fn f16_to_f32_slice_scalar, fn f32_to_f16_slice_scalar, fn exp_shift_sum_scalar, fn prepare_act, fn mxfp4_q8r_tile_scalar ....

#[allow(unused_imports)]
use super::*;


/// The gpt-oss expert activation ("swiglu-oai" in ggml): the gate is clamped from above, the linear
/// part to `[-limit, limit]`, and `out = gate * sigmoid(alpha * gate) * (linear + 1)`.
pub fn swiglu_oai_scalar(gate: &[f32], up: &[f32], alpha: f32, limit: f32, out: &mut [f32]) {
    for ((o, g), u) in out.iter_mut().zip(gate).zip(up) {
        let x = g.min(limit);
        let y = u.clamp(-limit, limit);
        let sigmoid = 1.0 / (1.0 + (alpha * -x).exp());
        *o = x * sigmoid * (1.0 + y);
    }
}

/// Converts IEEE half bit patterns to floats, `dst.len() == src.len()`.
pub fn f16_to_f32_slice_scalar(src: &[u16], dst: &mut [f32]) {
    for (d, s) in dst.iter_mut().zip(src) {
        *d = f16_to_f32(*s);
    }
}

/// Converts floats to IEEE half bit patterns (round to nearest even), `dst.len() == src.len()`.
pub fn f32_to_f16_slice_scalar(src: &[f32], dst: &mut [u16]) {
    for (d, s) in dst.iter_mut().zip(src) {
        *d = f32_to_f16(*s);
    }
}

/// Replaces every `x[i]` by `exp(x[i] - max)` and returns the sum of the results.
pub fn exp_shift_sum_scalar(x: &mut [f32], max: f32) -> f32 {
    let mut sum = 0.0f32;
    for v in x {
        *v = (*v - max).exp();
        sum += *v;
    }
    sum
}

/// Fill `bcast` and `corr` for an activation with the given `scales` and `quants`.
pub fn prepare_act(scales: &[f32], quants: &[i8], bcast: &mut [f32], corr: &mut [i32]) {
    for (ib, block) in quants.chunks_exact(32).enumerate() {
        bcast[ib * 8..ib * 8 + 8].fill(scales[ib]);
        let sum: i32 = block.iter().map(|q| i32::from(*q)).sum();
        corr[ib * 8..ib * 8 + 8].fill(0);
        corr[ib * 8] = -WEIGHT_BIAS * sum;
    }
}

/// A tile of MXFP4 rows by activations, portable: `out[r * acts.len() + a]`.
pub fn mxfp4_q8r_tile_scalar(x: &[&[u8]], acts: &[ActRef], out: &mut [f32]) {
    for (r, row) in x.iter().enumerate() {
        for (a, act) in acts.iter().enumerate() {
            out[r * acts.len() + a] = dot_mxfp4_q8r_scalar(row, act.scales, act.quants);
        }
    }
}

/// A tile of Q8_0 rows by activations, portable: `out[r * acts.len() + a]`.
pub fn q8_q8r_tile_scalar(x: &[&[u8]], acts: &[ActRef], out: &mut [f32]) {
    for (r, row) in x.iter().enumerate() {
        for (a, act) in acts.iter().enumerate() {
            out[r * acts.len() + a] = dot_q8_q8r_scalar(row, act.scales, act.quants);
        }
    }
}

/// One MXFP4 row against several activations, portable: `out[a]` is [`dot_mxfp4_q8r_scalar`] of `acts[a]`.
pub fn dot_mxfp4_q8r_multi_scalar(x: &[u8], acts: &[Q8rRef], out: &mut [f32]) {
    for (act, o) in acts.iter().zip(out) {
        *o = dot_mxfp4_q8r_scalar(x, act.scales, act.quants);
    }
}

/// One Q8_0 row against several activations, portable: `out[a]` is [`dot_q8_q8r_scalar`] of `acts[a]`,
/// which equals [`dot_q8_0_q8_0_scalar`] of the activation's Q8_0 blocks bit for bit.
pub fn dot_q8_0_q8r_multi_scalar(x: &[u8], acts: &[Q8rRef], out: &mut [f32]) {
    for (act, o) in acts.iter().zip(out) {
        *o = dot_q8_q8r_scalar(x, act.scales, act.quants);
    }
}

/// Quantize floats (a multiple of 32) to Q8_0 blocks: scale = amax / 127 stored as a half, quants
/// rounded to nearest even and clamped to `[-127, 127]`.
pub fn quantize_q8_0_scalar(x: &[f32], out: &mut [u8]) {
    for (xb, yb) in x.chunks_exact(32).zip(out.chunks_exact_mut(Q8_0_BYTES)) {
        let mut amax = 0.0f32;
        for v in xb {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        yb[..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
        for (j, v) in xb.iter().enumerate() {
            let q = (v * id).round_ties_even().clamp(-127.0, 127.0);
            yb[2 + j] = (q as i8) as u8;
        }
    }
}

pub(super) fn q8_block_isum(a: &[u8], b: &[u8]) -> i32 {
    a[2..]
        .iter()
        .zip(&b[2..])
        .map(|(p, q)| i32::from(*p as i8) * i32::from(*q as i8))
        .sum()
}

/// Q8_0 weights times Q8_0 activations.
pub fn dot_q8_0_q8_0_scalar(x: &[u8], y: &[u8]) -> f32 {
    let mut sum = 0.0f32;
    for (xb, yb) in x.chunks_exact(Q8_0_BYTES).zip(y.chunks_exact(Q8_0_BYTES)) {
        let d = f16_to_f32(load_u16(xb)) * f16_to_f32(load_u16(yb));
        sum += d * q8_block_isum(xb, yb) as f32;
    }
    sum
}

/// The exact integer sum of each Q8_0 x Q8_0 block.
pub fn q8_0_q8_0_isums_scalar(x: &[u8], y: &[u8], out: &mut [i32]) {
    for ((xb, yb), o) in x
        .chunks_exact(Q8_0_BYTES)
        .zip(y.chunks_exact(Q8_0_BYTES))
        .zip(out)
    {
        *o = q8_block_isum(xb, yb);
    }
}

/// Scalar tail shared by the SIMD int4 kernels: elements `from..` of the packed product.
pub(super) fn dot_i4i8_tail(w4: &[u8], x: &[i8], from: usize) -> i32 {
    let n = x.len();
    let mut sum = 0i32;
    let mut i = from;
    while i + 1 < n {
        let b = w4[i >> 1];
        sum += (i32::from(b & 0xF) - 8) * i32::from(x[i])
            + (i32::from(b >> 4) - 8) * i32::from(x[i + 1]);
        i += 2;
    }
    if i < n {
        sum += (i32::from(w4[i >> 1] & 0xF) - 8) * i32::from(x[i]);
    }
    sum
}
