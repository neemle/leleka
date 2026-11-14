//! Q4_K, Q5_K and Q6_K quantizers: importance-weighted per-block scale/minimum search, super-block scale packing,
//! requantization against the stored scales and bit packing; also best_iq4, the nearest IQ4 codebook level.

use super::nearest::{Qkx, Search, sum_sq};
use super::{EPS, h, nearest, pack_scale4, put_h, qkx, qp, qx, unpack_scale4};

pub(super) fn q45k(five: bool, x: &[f32], y: &mut [u8], qw: Option<&[f32]>) {
    let nmax = if five { 31 } else { 15 };
    let mut l = [0u8; 256];
    let search = q45k_search(five, x, &mut l, qw);
    // The sigma.sqrt() of the weighted implementation's no-imatrix branch is not used: public
    // quantize_q4/5_K selects reference when qw=None, exactly as pinned GGML.
    let (ls, lm, d, m) = q45k_scales(&search, qw.is_some());
    pack_scale4(&ls, &lm, &mut y[4..16]);
    put_h(y, 0, d);
    put_h(y, 2, m);
    q45k_requantize(x, y, nmax, &mut l);
    q45k_pack(five, y, &l);
}
/// Best (scale, minimum) of each 32-value block, with the levels of that fit in `l`.
fn q45k_search(five: bool, x: &[f32], l: &mut [u8; 256], qw: Option<&[f32]>) -> Search<8> {
    let nmax = if five { 31 } else { 15 };
    let sigma = 2.0 * sum_sq(x) / 256.0;
    let mut s = Search::<8>::new();
    let plain = Qkx {
        rmin: if five { -0.5 } else { -1.0 },
        rdelta: 0.1,
        nstep: if five { 15 } else { 20 },
        mad: false,
        third: false,
    };
    for k in 0..8 {
        let xb = &x[k * 32..k * 32 + 32];
        let w = q45k_weights(xb, qw.map(|q| &q[k * 32..k * 32 + 32]), sigma);
        for &v in &w {
            s.sw[k] += v;
        }
        let lb = &mut l[k * 32..k * 32 + 32];
        let (d, m) = if qw.is_some() { qkx(xb, nmax, &w, lb, Qkx::WEIGHTED) } else { qkx(xb, nmax, &w, lb, plain) };
        s.record(k, d, m);
    }
    s
}
/// Importance weights of a block: imatrix * sqrt(sigma + x^2), or rms + |x| without an imatrix.
fn q45k_weights(xb: &[f32], qb: Option<&[f32]>, sigma: f32) -> [f32; 32] {
    if let Some(q) = qb {
        return std::array::from_fn(|j| q[j] * (sigma + xb[j] * xb[j]).sqrt());
    }
    let avg = (sum_sq(xb) / 32.0).sqrt();
    std::array::from_fn(|j| avg + xb[j].abs())
}
/// The 6-bit scale and minimum levels of the blocks and the super-block (d, m).
fn q45k_scales(s: &Search<8>, weighted: bool) -> ([u8; 8], [u8; 8], f32, f32) {
    let mut ls = [0u8; 8];
    let mut lm = ls;
    if weighted {
        let (d, m) = (qp(&s.scales, 63, &mut ls, &s.sw), qp(&s.mins, 63, &mut lm, &s.sw));
        return (ls, lm, d, m);
    }
    let (si, mi) = s.factors(63.0);
    for k in 0..8 {
        ls[k] = (nearest(si * s.scales[k]) as u8).min(63);
        lm[k] = (nearest(mi * s.mins[k]) as u8).min(63);
    }
    let (d, m) = s.steps(63.0);
    (ls, lm, d, m)
}
/// Requantizes the values against the stored (rounded) d and m and the packed scales in y.
fn q45k_requantize(x: &[f32], y: &[u8], nmax: i32, l: &mut [u8; 256]) {
    let d = h(y, 0);
    let m = h(y, 2);
    for k in 0..8 {
        let (s, min) = unpack_scale4(&y[4..16], k);
        let ds = d * s as f32;
        if ds == 0.0 {
            continue;
        }
        let dm = m * min as f32;
        for j in 0..32 {
            l[k * 32 + j] = nearest((x[k * 32 + j] + dm) / ds).clamp(0, nmax) as u8;
        }
    }
}
/// Low nibbles from y[head], and for Q5_K the fifth bits in y[16..48].
fn q45k_pack(five: bool, y: &mut [u8], l: &[u8; 256]) {
    let head = if five {
        y[16..48].fill(0);
        48
    } else {
        16
    };
    for k in 0..4 {
        for j in 0..32 {
            let a = l[k * 64 + j];
            let b = l[k * 64 + j + 32];
            y[head + k * 32 + j] = (a & 15) | ((b & 15) << 4);
            if five {
                y[16 + j] |= (u8::from(a > 15) << (2 * k)) | (u8::from(b > 15) << (2 * k + 1));
            }
        }
    }
}
pub(super) fn q6k(x: &[f32], y: &mut [u8], qw: Option<&[f32]>) {
    let mut l = [0i8; 256];
    let (scales, maxs, amax) = q6k_search(x, &mut l, qw);
    if amax < EPS {
        y.fill(0);
        put_h(y, 208, 0.0);
        return;
    }
    let inv = -128.0 / maxs;
    put_h(y, 208, 1.0 / inv);
    for k in 0..16 {
        y[192 + k] = nearest(inv * scales[k]).min(127) as i8 as u8;
    }
    q6k_requantize(x, y, &mut l);
    q6k_pack(y, &l);
}
/// The scale of each 16-value block (levels of that fit in `l`), the scale of largest magnitude and that magnitude.
fn q6k_search(x: &[f32], l: &mut [i8; 256], qw: Option<&[f32]>) -> ([f32; 16], f32, f32) {
    let mut scales = [0.0; 16];
    let (mut maxs, mut amax) = (0.0, 0.0);
    for k in 0..16 {
        let d = qx(&x[k * 16..k * 16 + 16], 32, &mut l[k * 16..k * 16 + 16], 1, qw.map(|q| &q[k * 16..k * 16 + 16]));
        scales[k] = d;
        if d.abs() > amax {
            amax = d.abs();
            maxs = d;
        }
    }
    (scales, maxs, amax)
}
/// Requantizes the values against the stored (rounded) super-block scale and the block scales in y[192..208].
fn q6k_requantize(x: &[f32], y: &[u8], l: &mut [i8; 256]) {
    let d = h(y, 208);
    for k in 0..16 {
        let ds = d * y[192 + k] as i8 as f32;
        if ds == 0.0 {
            continue;
        }
        for j in 0..16 {
            l[k * 16 + j] = (nearest(x[k * 16 + j] / ds).clamp(-32, 31) + 32) as i8;
        }
    }
}
/// Low nibbles into y[..128], the high two bits into y[128..192].
fn q6k_pack(y: &mut [u8], l: &[i8; 256]) {
    for k in 0..2 {
        for j in 0..32 {
            let a = l[k * 128 + j] as u8;
            let b = l[k * 128 + j + 32] as u8;
            let c = l[k * 128 + j + 64] as u8;
            let d = l[k * 128 + j + 96] as u8;
            y[k * 64 + j] = (a & 15) | ((c & 15) << 4);
            y[k * 64 + j + 32] = (b & 15) | ((d & 15) << 4);
            y[128 + k * 32 + j] = (a >> 4) | ((b >> 4) << 2) | ((c >> 4) << 4) | ((d >> 4) << 6);
        }
    }
}
pub(super) fn best_iq4(x: f32) -> u8 {
    let v = &super::super::rust_codebooks::KVALUES_IQ4NL;
    if x <= v[0] as f32 {
        return 0;
    }
    if x >= v[15] as f32 {
        return 15;
    }
    let (mut lo, mut hi) = (0, 15);
    while hi - lo > 1 {
        let m = (lo + hi) / 2;
        if x < v[m] as f32 {
            hi = m;
        } else {
            lo = m;
        }
    }
    if x - (v[hi - 1] as f32) < (v[hi] as f32) - x { (hi - 1) as u8 } else { hi as u8 }
}
