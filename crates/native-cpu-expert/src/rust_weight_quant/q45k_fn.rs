//! Moved out of the parent module by STRA-338: fn q45k, fn q6k, fn best_iq4.

#[allow(unused_imports)]
use super::*;

pub(super) fn q45k(five: bool, x: &[f32], y: &mut [u8], qw: Option<&[f32]>) {
    let nmax = if five { 31 } else { 15 };
    let mut l = [0u8; 256];
    let mut scales = [0.0; 8];
    let mut mins = scales;
    let mut sw = scales;
    let (mut maxs, mut maxm) = (0.0, 0.0);
    let mut sum = 0.0;
    for &v in x {
        sum += v * v;
    }
    let sigma = 2.0 * sum / 256.0;
    let av = sigma.sqrt();
    for k in 0..8 {
        let xb = &x[k * 32..k * 32 + 32];
        let w: [f32; 32] = if let Some(q) = qw {
            std::array::from_fn(|j| q[k * 32 + j] * (sigma + xb[j] * xb[j]).sqrt())
        } else {
            let mut s = 0.0;
            for &v in xb {
                s += v * v;
            }
            let avg = (s / 32.0).sqrt();
            std::array::from_fn(|j| avg + xb[j].abs())
        };
        for &v in &w {
            sw[k] += v;
        }
        let (d, m) = if qw.is_some() {
            qkx(xb, nmax, &w, &mut l[k * 32..k * 32 + 32], -0.9, 0.05, 36, false, true)
        } else {
            qkx(
                xb,
                nmax,
                &w,
                &mut l[k * 32..k * 32 + 32],
                if five { -0.5 } else { -1.0 },
                0.1,
                if five { 15 } else { 20 },
                false,
                false,
            )
        };
        scales[k] = d;
        mins[k] = m;
        if d > maxs {
            maxs = d;
        }
        if m > maxm {
            maxm = m;
        }
    }
    // av belongs to the weighted implementation's no-imatrix branch; public
    // quantize_q4/5_K selects reference when qw=None, exactly as pinned GGML.
    let _ = av;
    let mut ls = [0u8; 8];
    let mut lm = ls;
    let (d, m) = if qw.is_some() {
        (qp(&scales, 63, &mut ls, &sw), qp(&mins, 63, &mut lm, &sw))
    } else {
        let si = if maxs > 0.0 { 63.0 / maxs } else { 0.0 };
        let mi = if maxm > 0.0 { 63.0 / maxm } else { 0.0 };
        for k in 0..8 {
            ls[k] = (nearest(si * scales[k]) as u8).min(63);
            lm[k] = (nearest(mi * mins[k]) as u8).min(63);
        }
        (maxs / 63.0, maxm / 63.0)
    };
    pack_scale4(&ls, &lm, &mut y[4..16]);
    put_h(y, 0, d);
    put_h(y, 2, m);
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
pub(super) fn q6k(x: &[f32], y: &mut [u8], qw: Option<&[f32]>) {
    let mut l = [0i8; 256];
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
