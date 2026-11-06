//! Moved out of the parent module by STRA-338: fn q45k, fn q6k, fn best_iq4.

#[allow(unused_imports)]
use super::*;

/// The eight 32-element sub-block fits of a Q4_K / Q5_K block: scales, minimums, weight sums and their maxima.
struct Subfits {
    l: [u8; 256],
    scales: [f32; 8],
    mins: [f32; 8],
    sw: [f32; 8],
    maxs: f32,
    maxm: f32,
}
/// The weights of one sub-block: the imatrix scaled by the block energy, or the unweighted magnitude rule.
fn q45_weights(xb: &[f32], qw: Option<&[f32]>, k: usize, sigma: f32) -> [f32; 32] {
    if let Some(q) = qw {
        std::array::from_fn(|j| q[k * 32 + j] * (sigma + xb[j] * xb[j]).sqrt())
    } else {
        let avg = (sum_squares(xb) / 32.0).sqrt();
        std::array::from_fn(|j| avg + xb[j].abs())
    }
}
fn q45_subfit(xb: &[f32], nmax: i32, five: bool, w: &[f32; 32], l: &mut [u8], weighted: bool) -> (f32, f32) {
    if weighted {
        qkx(xb, nmax, w, l, -0.9, 0.05, 36, false, true)
    } else {
        let (rmin, nstep) = if five { (-0.5, 15) } else { (-1.0, 20) };
        qkx(xb, nmax, w, l, rmin, 0.1, nstep, false, false)
    }
}
fn q45_fit_blocks(x: &[f32], qw: Option<&[f32]>, five: bool, sigma: f32) -> Subfits {
    let nmax = if five { 31 } else { 15 };
    let mut f = Subfits { l: [0; 256], scales: [0.0; 8], mins: [0.0; 8], sw: [0.0; 8], maxs: 0.0, maxm: 0.0 };
    for k in 0..8 {
        let xb = &x[k * 32..k * 32 + 32];
        let w = q45_weights(xb, qw, k, sigma);
        for &v in &w {
            f.sw[k] += v;
        }
        let (d, m) = q45_subfit(xb, nmax, five, &w, &mut f.l[k * 32..k * 32 + 32], qw.is_some());
        f.scales[k] = d;
        f.mins[k] = m;
        if d > f.maxs {
            f.maxs = d;
        }
        if m > f.maxm {
            f.maxm = m;
        }
    }
    f
}
/// The 6-bit scale and minimum codes of the eight sub-blocks, with the super-block scale and minimum.
fn q45_scale_codes(f: &Subfits, weighted: bool) -> ([u8; 8], [u8; 8], f32, f32) {
    let mut ls = [0u8; 8];
    let mut lm = ls;
    if weighted {
        let d = qp(&f.scales, 63, &mut ls, &f.sw);
        let m = qp(&f.mins, 63, &mut lm, &f.sw);
        return (ls, lm, d, m);
    }
    let si = if f.maxs > 0.0 { 63.0 / f.maxs } else { 0.0 };
    let mi = if f.maxm > 0.0 { 63.0 / f.maxm } else { 0.0 };
    for k in 0..8 {
        ls[k] = (nearest(si * f.scales[k]) as u8).min(63);
        lm[k] = (nearest(mi * f.mins[k]) as u8).min(63);
    }
    (ls, lm, f.maxs / 63.0, f.maxm / 63.0)
}
/// Re-derives the levels against the stored (half-rounded) scale and minimum of every sub-block.
fn q45_requantize(x: &[f32], y: &[u8], l: &mut [u8; 256], nmax: i32) {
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
fn q45_pack_levels(l: &[u8; 256], y: &mut [u8], five: bool) {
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
                if a > 15 {
                    y[16 + j] |= 1 << (2 * k);
                }
                if b > 15 {
                    y[16 + j] |= 2 << (2 * k);
                }
            }
        }
    }
}
pub(super) fn q45k(five: bool, x: &[f32], y: &mut [u8], qw: Option<&[f32]>) {
    let nmax = if five { 31 } else { 15 };
    let sigma = 2.0 * sum_squares(x) / 256.0;
    // The weighted implementation's no-imatrix branch is not used: public
    // quantize_q4/5_K selects reference when qw=None, exactly as pinned GGML.
    let mut f = q45_fit_blocks(x, qw, five, sigma);
    let (ls, lm, d, m) = q45_scale_codes(&f, qw.is_some());
    pack_scale4(&ls, &lm, &mut y[4..16]);
    put_h(y, 0, d);
    put_h(y, 2, m);
    q45_requantize(x, y, &mut f.l, nmax);
    q45_pack_levels(&f.l, y, five);
}
/// The sixteen 16-element sub-block scales of a Q6_K block, with the one of largest magnitude.
fn q6_fit_blocks(x: &[f32], qw: Option<&[f32]>, l: &mut [i8; 256]) -> ([f32; 16], f32, f32) {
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
fn q6_requantize(x: &[f32], y: &[u8], l: &mut [i8; 256]) {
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
fn q6_pack_levels(l: &[i8; 256], y: &mut [u8]) {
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
pub(super) fn q6k(x: &[f32], y: &mut [u8], qw: Option<&[f32]>) {
    let mut l = [0i8; 256];
    let (scales, maxs, amax) = q6_fit_blocks(x, qw, &mut l);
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
    q6_requantize(x, y, &mut l);
    q6_pack_levels(&l, y);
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
