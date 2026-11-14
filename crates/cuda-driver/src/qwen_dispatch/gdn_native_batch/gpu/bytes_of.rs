//! Host-side numerics of the GDN prefill GPU smoke test: byte/word/half conversions, FP16/BF16 rounding, Q8_0 blocks,
//! deterministic input patterns, and the host reference of every original kernel (gates, conv, L2, recurrence, norm).

use super::{C, EPS, HISTORY_WORDS, HV, HostInputs, Q8_0_BLOCK, Reference, S, ZV};

// ---------------------------------------------------------------- host numerics helpers
pub(super) fn bytes_of(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}
pub(super) fn words_of(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<4>().0.iter().map(|w| f32::from_le_bytes(*w)).collect()
}
pub(super) fn halves_of(bytes: &[u8]) -> Vec<u16> {
    bytes.as_chunks::<2>().0.iter().map(|w| u16::from_le_bytes(*w)).collect()
}
pub(super) fn f16_bits(f: f32) -> u16 {
    let x = f.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let exp = ((x >> 23) & 0xff) as i32;
    let man = x & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        return f16_subnormal(sign, man, e);
    }
    let mut h = ((e as u32) << 10) | (man >> 13);
    let rem = man & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && h & 1 == 1) {
        h += 1;
    }
    sign | h as u16
}
/// The binary16 of a magnitude below the smallest normal (`e` is the biased binary16 exponent, at most 0).
fn f16_subnormal(sign: u16, man: u32, e: i32) -> u16 {
    if e < -10 {
        return sign;
    }
    let m = man | 0x80_0000;
    let shift = (14 - e) as u32;
    let mut h = (m >> shift) as u16;
    let rem = m & ((1 << shift) - 1);
    let mid = 1 << (shift - 1);
    if rem > mid || (rem == mid && h & 1 == 1) {
        h += 1;
    }
    sign | h
}
pub(super) fn f16_value(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as i32;
    let man = (h & 0x3ff) as u32;
    if exp == 0 {
        let v = man as f32 * 2f32.powi(-24);
        return if sign != 0 { -v } else { v };
    }
    if exp == 0x1f {
        return f32::from_bits(sign | 0x7f80_0000 | (man << 13));
    }
    f32::from_bits(sign | (((exp - 15 + 127) as u32) << 23) | (man << 13))
}
pub(super) fn bf_bits(f: f32) -> u16 {
    let mut u = f.to_bits();
    u = u.wrapping_add(0x7fff + ((u >> 16) & 1));
    (u >> 16) as u16
}
pub(super) fn bf_value(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}
pub(super) fn sigm(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
pub(super) fn pattern(count: usize, salt: usize, modulus: usize, scale: f32, offset: f32) -> Vec<f32> {
    (0..count).map(|i| ((i * 7 + salt * 13) % modulus) as f32 * scale - offset).collect()
}
pub(super) fn close(a: f32, b: f32, tolerance: f32) -> bool {
    (a - b).abs() <= tolerance * (1.0 + b.abs())
}

/// Q8_0 blocks of a `rows x cols` matrix and its exact FP16 dequantization.
pub(super) fn q8_0(rows: usize, cols: usize, salt: usize) -> (Vec<u8>, Vec<u16>) {
    let mut blocks = Vec::with_capacity(rows * cols / 32 * Q8_0_BLOCK);
    let mut half = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for b in 0..cols / 32 {
            let scale = f16_bits(0.0078125 * (1 + (r + b + salt) % 3) as f32);
            blocks.extend_from_slice(&scale.to_le_bytes());
            for j in 0..32 {
                let q = ((r * 31 + b * 17 + j * 5 + salt) % 41) as i32 - 20;
                blocks.push(q as i8 as u8);
                half.push(f16_bits(q as f32 * f16_value(scale)));
            }
        }
    }
    (blocks, half)
}
/// The adapter outputs the host reference starts from: the qkv, z and (last) interleaved ab words.
pub(super) struct Projections<'a> {
    pub(super) qkv: &'a [f32],
    pub(super) z: &'a [f32],
    pub(super) ab: &'a [f32],
}
pub(super) fn reference(tokens: usize, projections: Projections<'_>, host: &HostInputs) -> Reference {
    let Projections { qkv, z, ab } = projections;
    let HostInputs { history, conv_w, dt, a, gamma, state, .. } = host;
    let (gate, beta) = reference_gates(tokens, ab, dt, a);
    let mut h = reference_conv(tokens, qkv, history, conv_w);
    let next_history = reference_next_history(tokens, qkv, history);
    reference_l2(tokens, &mut h);
    let (next_state, mut y) = reference_recurrence(tokens, [&h, &gate, &beta], state);
    let y16 = reference_out_norm(tokens, &mut y, z, gamma);
    Reference { h, next_history, next_state, y, y16 }
}

/// `gdn_gates`: the gate (softplus) and the sigmoid beta of every row.
fn reference_gates(tokens: usize, ab: &[f32], dt: &[f32], a: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let mut gate = vec![0f32; tokens * HV];
    let mut beta = vec![0f32; tokens * HV];
    for t in 0..tokens {
        for h in 0..HV {
            let v = ab[t * 2 * HV + h] + dt[h];
            gate[t * HV + h] = (if v > 20.0 { v } else { v.exp().ln_1p() }) * a[h];
            beta[t * HV + h] = sigm(ab[t * 2 * HV + HV + h]);
        }
    }
    (gate, beta)
}

/// `gdn_conv`: the 4-tap causal convolution + SiLU of every channel over the chunk.
fn reference_conv(tokens: usize, qkv: &[f32], history: &[f32], conv_w: &[f32]) -> Vec<f32> {
    let mut h = vec![0f32; tokens * C];
    for c in 0..C {
        let (mut v0, mut v1, mut v2) = (history[c * 3], history[c * 3 + 1], history[c * 3 + 2]);
        let w = &conv_w[c * 4..c * 4 + 4];
        for t in 0..tokens {
            let x = qkv[t * C + c];
            let s = v0 * w[0] + v1 * w[1] + v2 * w[2] + x * w[3];
            h[t * C + c] = s / (1.0 + (-s).exp());
            (v0, v1, v2) = (v1, v2, x);
        }
    }
    h
}

/// The history after the chunk: the last three inputs of every channel.
fn reference_next_history(tokens: usize, qkv: &[f32], history: &[f32]) -> Vec<f32> {
    let mut next_history = vec![0f32; HISTORY_WORDS];
    for c in 0..C {
        for k in 0..3 {
            let t = tokens as isize - 3 + k as isize;
            next_history[c * 3 + k] = if t >= 0 { qkv[t as usize * C + c] } else { history[c * 3 + (t + 3) as usize] };
        }
    }
    next_history
}

/// `gdn_l2`: in-place L2 normalization of the 32 Q/K heads of every row.
fn reference_l2(tokens: usize, h: &mut [f32]) {
    for t in 0..tokens {
        for head in 0..2 * 16 {
            let x = &mut h[t * C + head * S..t * C + head * S + S];
            let ss: f32 = x.iter().map(|v| v * v).sum();
            let scale = 1.0 / (ss + EPS).sqrt();
            x.iter_mut().for_each(|v| *v *= scale);
        }
    }
}

/// `gdn_rec_cols_pipe`: the whole-chunk recurrence over `[h, gate, beta]`; returns the next state and the readout.
fn reference_recurrence(tokens: usize, [h, gate, beta]: [&[f32]; 3], state: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let mut next_state = state.to_vec();
    let mut y = vec![0f32; tokens * ZV];
    for head in 0..HV {
        let qh = head % 16;
        for t in 0..tokens {
            let q = &h[t * C + qh * S..t * C + qh * S + S];
            let k = &h[t * C + 16 * S + qh * S..t * C + 16 * S + qh * S + S];
            let g = gate[t * HV + head].exp();
            for col in 0..S {
                let mut kv = 0f32;
                for row in 0..S {
                    kv += next_state[(row * HV + head) * S + col] * k[row];
                }
                let delta = (h[t * C + 2 * 16 * S + head * S + col] - g * kv) * beta[t * HV + head];
                let mut o = 0f32;
                for row in 0..S {
                    let at = (row * HV + head) * S + col;
                    next_state[at] = g * next_state[at] + k[row] * delta;
                    o += next_state[at] * q[row];
                }
                y[t * ZV + head * S + col] = o / (S as f32).sqrt();
            }
        }
    }
    (next_state, y)
}

/// `gdn_out_norm`: in place on `y`, gated by `z`; returns the half image of the normalized readout.
fn reference_out_norm(tokens: usize, y: &mut [f32], z: &[f32], gamma: &[f32]) -> Vec<u16> {
    let mut y16 = vec![0u16; tokens * ZV];
    for t in 0..tokens {
        for head in 0..HV {
            let at = t * ZV + head * S;
            let ss: f32 = y[at..at + S].iter().map(|v| v * v).sum();
            for col in 0..S {
                let v = y[at + col] / (ss / S as f32 + EPS).sqrt() * gamma[col] * sigm(z[at + col]);
                y[at + col] = v;
                y16[at + col] = f16_bits(v);
            }
        }
    }
    y16
}
