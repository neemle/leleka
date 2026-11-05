//! Moved out of the parent module by STRA-338: fn e8m0_half, fn f16_to_f32, fn f32_to_f16, fn load_u16, fn dot_i8i8_scalar, fn dot_i4i8_scalar ....

#[allow(unused_imports)]
use super::*;


// ------------------------------------------------------------------ portable helpers ----------

/// `2^(e - 128)`: the E8M0 scale times one half, as ggml uses it with the doubled value table.
pub fn e8m0_half(e: u8) -> f32 {
    let bits = if e < 2 {
        0x0020_0000u32 << e
    } else {
        (u32::from(e) - 1) << 23
    };
    f32::from_bits(bits)
}

/// IEEE binary16 to binary32 for every bit pattern.
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let mut exp = u32::from((h >> 10) & 0x1F);
    let mut man = u32::from(h & 0x3FF);
    let bits = if exp == 0 {
        if man == 0 {
            sign
        } else {
            exp = 113; // 127 - 14
            while man & 0x400 == 0 {
                man <<= 1;
                exp -= 1;
            }
            man &= 0x3FF;
            sign | (exp << 23) | (man << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (man << 13)
    } else {
        sign | ((exp + 112) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

/// IEEE binary32 to binary16, round to nearest even, overflow to infinity.
pub fn f32_to_f16(f: f32) -> u16 {
    let magic = f32::from_bits(((127 - 15) + (23 - 10) + 1) << 23);
    let mut u = f.to_bits();
    let sign = u & 0x8000_0000;
    u ^= sign;
    let o: u16 = if u >= ((127 + 16) << 23) {
        if u > (255 << 23) { 0x7E00 } else { 0x7C00 }
    } else if u < (113 << 23) {
        let r = f32::from_bits(u) + magic;
        (r.to_bits() - magic.to_bits()) as u16
    } else {
        let odd = (u >> 13) & 1;
        u = u.wrapping_add((15u32.wrapping_sub(127) << 23).wrapping_add(0xFFF));
        u += odd;
        (u >> 13) as u16
    };
    o | (sign >> 16) as u16
}

pub(super) fn load_u16(b: &[u8]) -> u16 {
    u16::from_le_bytes([b[0], b[1]])
}

// ------------------------------------------------------------------ portable kernels ----------

/// Exact `sum(w[i] * x[i])`.
pub fn dot_i8i8_scalar(w: &[i8], x: &[i8]) -> i32 {
    w.iter()
        .zip(x)
        .map(|(a, b)| i32::from(*a) * i32::from(*b))
        .sum()
}

/// Packed int4 weights (`value = nibble - 8`, element `2k` in the low nibble) times int8.
pub fn dot_i4i8_scalar(w4: &[u8], x: &[i8]) -> i32 {
    dot_i4i8_tail(w4, x, 0)
}

pub(super) fn mxfp4_block_isum(xb: &[u8], q8: &[u8]) -> i32 {
    let mut sum = 0i32;
    for j in 0..16 {
        let b = xb[1 + j];
        sum += i32::from(KVALUES_MXFP4[usize::from(b & 0xF)]) * i32::from(q8[j] as i8)
            + i32::from(KVALUES_MXFP4[usize::from(b >> 4)]) * i32::from(q8[j + 16] as i8);
    }
    sum
}

/// MXFP4 weights times Q8_0 activations (ggml layouts), blocks summed in order in float.
pub fn dot_mxfp4_q8_0_scalar(x: &[u8], y: &[u8]) -> f32 {
    let mut sum = 0.0f32;
    for (xb, yb) in x.chunks_exact(MXFP4_BYTES).zip(y.chunks_exact(Q8_0_BYTES)) {
        let d = f16_to_f32(load_u16(yb)) * e8m0_half(xb[0]);
        sum += d * mxfp4_block_isum(xb, &yb[2..]) as f32;
    }
    sum
}

/// The exact integer sum of each MXFP4 x Q8_0 block.
pub fn mxfp4_q8_0_isums_scalar(x: &[u8], y: &[u8], out: &mut [i32]) {
    for ((xb, yb), o) in x
        .chunks_exact(MXFP4_BYTES)
        .zip(y.chunks_exact(Q8_0_BYTES))
        .zip(out)
    {
        *o = mxfp4_block_isum(xb, &yb[2..]);
    }
}

/// MXFP4 weights times an activation in the "q8r" layout (f32 scales, contiguous int8 quants).
pub fn dot_mxfp4_q8r_scalar(x: &[u8], ys: &[f32], yq: &[i8]) -> f32 {
    let mut sum = 0.0f32;
    for (ib, xb) in x.chunks_exact(MXFP4_BYTES).enumerate() {
        let q8 = &yq[ib * 32..ib * 32 + 32];
        let mut isum = 0i32;
        for j in 0..16 {
            let b = xb[1 + j];
            isum += i32::from(KVALUES_MXFP4[usize::from(b & 0xF)]) * i32::from(q8[j])
                + i32::from(KVALUES_MXFP4[usize::from(b >> 4)]) * i32::from(q8[j + 16]);
        }
        sum += (ys[ib] * e8m0_half(xb[0])) * isum as f32;
    }
    sum
}

/// Q8_0 weights times an activation in the "q8r" layout.
pub fn dot_q8_q8r_scalar(x: &[u8], ys: &[f32], yq: &[i8]) -> f32 {
    let mut sum = 0.0f32;
    for (ib, xb) in x.chunks_exact(Q8_0_BYTES).enumerate() {
        let isum: i32 = xb[2..]
            .iter()
            .zip(&yq[ib * 32..ib * 32 + 32])
            .map(|(w, a)| i32::from(*w as i8) * i32::from(*a))
            .sum();
        sum += (f16_to_f32(load_u16(xb)) * ys[ib]) * isum as f32;
    }
    sum
}

/// `out[g * n + i] = scale * dot(q[g * hd ..][..hd], keys[i * stride ..][..hd])` for each head `g` and
/// position `i < n`, with `hd = q.len() / heads`.
pub fn attn_scores_scalar(
    q: &[f32],
    heads: usize,
    keys: &[f32],
    stride: usize,
    n: usize,
    scale: f32,
    out: &mut [f32],
) {
    let hd = q.len() / heads;
    for g in 0..heads {
        let query = &q[g * hd..(g + 1) * hd];
        for i in 0..n {
            let k = &keys[i * stride..i * stride + hd];
            let mut dot = 0.0f32;
            for (a, b) in query.iter().zip(k) {
                dot += a * b;
            }
            out[g * n + i] = dot * scale;
        }
    }
}

/// `out[g * hd ..][..hd] = sum_i weights[g * n + i] * values[i * stride ..][..hd]`, with
/// `hd = out.len() / heads`.
pub fn attn_weighted_sum_scalar(
    weights: &[f32],
    heads: usize,
    n: usize,
    values: &[f32],
    stride: usize,
    out: &mut [f32],
) {
    let hd = out.len() / heads;
    out.fill(0.0);
    for g in 0..heads {
        for i in 0..n {
            let w = weights[g * n + i];
            for (o, v) in out[g * hd..(g + 1) * hd]
                .iter_mut()
                .zip(&values[i * stride..i * stride + hd])
            {
                *o += w * v;
            }
        }
    }
}

/// As [`attn_scores_scalar`] with the keys stored as IEEE half floats (bit patterns).
pub fn attn_scores_f16_scalar(
    q: &[f32],
    heads: usize,
    keys: &[u16],
    stride: usize,
    n: usize,
    scale: f32,
    out: &mut [f32],
) {
    let hd = q.len() / heads;
    for g in 0..heads {
        let query = &q[g * hd..(g + 1) * hd];
        for i in 0..n {
            let k = &keys[i * stride..i * stride + hd];
            let mut dot = 0.0f32;
            for (a, b) in query.iter().zip(k) {
                dot += a * f16_to_f32(*b);
            }
            out[g * n + i] = dot * scale;
        }
    }
}

/// As [`attn_weighted_sum_scalar`] with the values stored as IEEE half floats.
pub fn attn_weighted_sum_f16_scalar(
    weights: &[f32],
    heads: usize,
    n: usize,
    values: &[u16],
    stride: usize,
    out: &mut [f32],
) {
    let hd = out.len() / heads;
    out.fill(0.0);
    for g in 0..heads {
        for i in 0..n {
            let w = weights[g * n + i];
            for (o, v) in out[g * hd..(g + 1) * hd]
                .iter_mut()
                .zip(&values[i * stride..i * stride + hd])
            {
                *o += w * f16_to_f32(*v);
            }
        }
    }
}
