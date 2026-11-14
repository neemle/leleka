//! Scalar quantizers for the 4-bit float, ternary (TQ1/TQ2), Q2_K and Q3_K formats, with the packing and
//! unpacking of their 3-bit and 4-bit block scales.

use super::nearest::{Qkx, Search, sum_sq};
use super::{FP4, Kind, e8_half, h, max_signed, nearest, pack_ue4, put_h, q3, qkx, qp, qx, ue4};

pub(super) fn best_fp4(x: f32, d: f32) -> u8 {
    let mut best = 0;
    let mut error = (FP4[0] as f32 * d - x).abs();
    for i in 1..16 {
        let e = (FP4[i] as f32 * d - x).abs();
        if e < error {
            best = i;
            error = e;
        }
    }
    best as u8
}
pub(super) fn fp4(kind: Kind, x: &[f32], y: &mut [u8]) {
    if kind == Kind::MxFp4 {
        let (a, _) = max_signed(x);
        let e = if a > 0.0 { (a.log2().floor() - 2.0 + 127.0) as i32 as u8 } else { 0 };
        y[0] = e;
        let d = e8_half(e);
        for j in 0..16 {
            y[j + 1] = best_fp4(x[j], d) | (best_fp4(x[j + 16], d) << 4);
        }
    } else {
        for s in 0..4 {
            let xb = &x[s * 16..s * 16 + 16];
            let (a, _) = max_signed(xb);
            let e = pack_ue4(a / 6.0);
            y[s] = e;
            let d = ue4(e);
            for j in 0..8 {
                y[4 + s * 8 + j] = best_fp4(xb[j], d) | (best_fp4(xb[j + 8], d) << 4);
            }
        }
    }
}
pub(super) fn ternary(kind: Kind, x: &[f32], y: &mut [u8]) {
    let (a, _) = max_signed(x);
    let inv = if a != 0.0 { 1.0 / a } else { 0.0 };
    if kind == Kind::Tq2 {
        put_h(y, 64, a);
        tq2_levels(x, y, inv);
    } else {
        put_h(y, 52, a);
        tq1_levels(x, y, inv);
    }
}
fn tq2_levels(x: &[f32], y: &mut [u8], inv: f32) {
    for p in 0..2 {
        for j in 0..32 {
            let mut q = 0;
            for k in 0..4 {
                q |= ((((x[p * 128 + k * 32 + j] * inv).round() as i32 + 1) & 3) as u8) << (2 * k);
            }
            y[p * 32 + j] = q;
        }
    }
}
fn tq1_levels(x: &[f32], y: &mut [u8], inv: f32) {
    for (start, step, out, n) in [(0, 32, 0, 32), (160, 16, 32, 16), (240, 4, 48, 4)] {
        for j in 0..n {
            let mut q = 0u16;
            for k in 0..if start == 240 { 4 } else { 5 } {
                q = q * 3 + ((x[start + k * step + j] * inv).round() as i32 + 1) as u16;
            }
            if start == 240 {
                q *= 3;
            }
            y[out + j] = ((q * 256 + 242) / 243) as u8;
        }
    }
}
pub(super) fn pack_k2(l: &[u8], y: &mut [u8]) {
    for p in 0..2 {
        for j in 0..32 {
            y[p * 32 + j] =
                l[p * 128 + j] | (l[p * 128 + j + 32] << 2) | (l[p * 128 + j + 64] << 4) | (l[p * 128 + j + 96] << 6);
        }
    }
}
pub(super) fn q2k(x: &[f32], y: &mut [u8], qw: Option<&[f32]>) {
    let mut l = [0u8; 256];
    let search = q2k_search(x, &mut l, qw);
    let (ls, lm, d, m) = q2k_scales(&search, qw.is_some());
    put_h(y, 80, d);
    put_h(y, 82, m);
    let (d, m) = (h(y, 80), h(y, 82));
    q2k_requantize(x, y, [&ls, &lm], (d, m), &mut l);
    pack_k2(&l, &mut y[16..80]);
}
/// Best (scale, minimum) of each 16-value block, with the levels of that fit in `l`.
fn q2k_search(x: &[f32], l: &mut [u8; 256], qw: Option<&[f32]>) -> Search<16> {
    let sigma = sum_sq(x) / 256.0;
    let mut s = Search::<16>::new();
    let plain = Qkx { rmin: -0.5, rdelta: 0.1, nstep: 15, mad: true, third: false };
    for k in 0..16 {
        let xb = &x[k * 16..k * 16 + 16];
        let w: [f32; 16] = std::array::from_fn(|j| {
            if let Some(q) = qw { q[k * 16 + j] * (sigma + xb[j] * xb[j]).sqrt() } else { xb[j].abs() }
        });
        for &v in &w {
            s.sw[k] += v;
        }
        let (d, m) = if qw.is_some() {
            qkx(xb, 3, &w, &mut l[k * 16..k * 16 + 16], Qkx::WEIGHTED)
        } else {
            qkx(xb, 3, &w, &mut l[k * 16..k * 16 + 16], plain)
        };
        s.record(k, d, m);
    }
    s
}
/// The 4-bit scale and minimum levels of the blocks and the super-block (d, m).
fn q2k_scales(s: &Search<16>, weighted: bool) -> ([u8; 16], [u8; 16], f32, f32) {
    let mut ls = [0u8; 16];
    let mut lm = ls;
    if weighted {
        let (d, m) = (qp(&s.scales, 15, &mut ls, &s.sw), qp(&s.mins, 15, &mut lm, &s.sw));
        return (ls, lm, d, m);
    }
    let (si, mi) = s.factors(15.0);
    for k in 0..16 {
        ls[k] = nearest(si * s.scales[k]) as u8;
        lm[k] = nearest(mi * s.mins[k]) as u8;
    }
    let (d, m) = s.steps(15.0);
    (ls, lm, d, m)
}
/// Stores the packed scales in y[..16] and requantizes the values against the stored (rounded) d and m.
fn q2k_requantize(x: &[f32], y: &mut [u8], levels: [&[u8; 16]; 2], dm: (f32, f32), l: &mut [u8; 256]) {
    let [ls, lm] = levels;
    let (d, m) = dm;
    for k in 0..16 {
        y[k] = ls[k] | (lm[k] << 4);
        let ds = d * (y[k] & 15) as f32;
        if ds == 0.0 {
            continue;
        }
        let dm = m * (y[k] >> 4) as f32;
        for j in 0..16 {
            l[k * 16 + j] = nearest((x[k * 16 + j] + dm) / ds).clamp(0, 3) as u8;
        }
    }
}
pub(super) fn pack_scale3(l: &[i8; 16], y: &mut [u8]) {
    y.fill(0);
    for j in 0..16 {
        let q = l[j] as u8;
        if j < 8 {
            y[j] = q & 15;
        } else {
            y[j - 8] |= (q & 15) << 4;
        }
        y[j % 4 + 8] |= (q >> 4) << (2 * (j / 4));
    }
}
pub(super) fn unpack_scale3(y: &[u8], j: usize) -> i32 {
    let low = if j < 8 { y[j] & 15 } else { y[j - 8] >> 4 };
    (low | (((y[8 + j % 4] >> (2 * (j / 4))) & 3) << 4)) as i32 - 32
}
pub(super) fn q3k(x: &[f32], y: &mut [u8], qw: Option<&[f32]>) {
    let mut l = [0i8; 256];
    let (scales, sw, maxs) = q3k_search(x, &mut l, qw);
    let mut ls = [0i8; 16];
    let d = q3k_scale(&scales, &sw, maxs, &mut ls, qw.is_some());
    pack_scale3(&ls, &mut y[96..108]);
    put_h(y, 108, d);
    let d = h(y, 108);
    q3k_requantize(x, y, d, &mut l);
    q3k_pack(y, &mut l);
}
/// The scale of each 16-value block (levels of that fit in `l`), the block weights, and the scale of largest magnitude.
fn q3k_search(x: &[f32], l: &mut [i8; 256], qw: Option<&[f32]>) -> ([f32; 16], [f32; 16], f32) {
    let mut scales = [0.0; 16];
    let mut sw = scales;
    let mut maxs = 0.0;
    let mut amax = 0.0;
    let sigma = 2.0 * sum_sq(x) / 256.0;
    for k in 0..16 {
        let xb = &x[k * 16..k * 16 + 16];
        scales[k] = if let Some(q) = qw {
            let w: [f32; 16] = std::array::from_fn(|j| q[k * 16 + j] * (sigma + xb[j] * xb[j]).sqrt());
            for &v in &w {
                sw[k] += v;
            }
            qx(xb, 4, &mut l[k * 16..k * 16 + 16], 1, Some(&w))
        } else {
            q3(xb, &mut l[k * 16..k * 16 + 16])
        };
        if scales[k].abs() > amax {
            amax = scales[k].abs();
            maxs = scales[k];
        }
    }
    (scales, sw, maxs)
}
/// The super-block scale; the 6-bit block scale levels go to `ls`.
fn q3k_scale(scales: &[f32; 16], sw: &[f32; 16], maxs: f32, ls: &mut [i8; 16], weighted: bool) -> f32 {
    if weighted {
        return qx(scales, 32, ls, 1, Some(sw));
    }
    if maxs == 0.0 {
        return 0.0;
    }
    let inv = -32.0 / maxs;
    for k in 0..16 {
        ls[k] = (nearest(inv * scales[k]).clamp(-32, 31) + 32) as i8;
    }
    1.0 / inv
}
/// Requantizes the values against the stored (rounded) super-block scale `d` and the packed block scales in y.
fn q3k_requantize(x: &[f32], y: &[u8], d: f32, l: &mut [i8; 256]) {
    for k in 0..16 {
        let ds = d * unpack_scale3(&y[96..108], k) as f32;
        if ds == 0.0 {
            continue;
        }
        for j in 0..16 {
            l[k * 16 + j] = (nearest(x[k * 16 + j] / ds).clamp(-4, 3) + 4) as i8;
        }
    }
}
/// High bits into y[..32], the low two bits into y[32..96].
fn q3k_pack(y: &mut [u8], l: &mut [i8; 256]) {
    y[..32].fill(0);
    let mut low = [0u8; 256];
    for j in 0..256 {
        if l[j] > 3 {
            y[j % 32] |= 1 << (j / 32);
            l[j] -= 4;
        }
        low[j] = l[j] as u8;
    }
    pack_k2(&low, &mut y[32..96]);
}
pub(super) fn pack_scale4(ls: &[u8; 8], lm: &[u8; 8], y: &mut [u8]) {
    for j in 0..8 {
        let s = ls[j];
        let m = lm[j];
        if j < 4 {
            y[j] = s;
            y[j + 4] = m;
        } else {
            y[j + 4] = (s & 15) | ((m & 15) << 4);
            y[j - 4] |= (s >> 4) << 6;
            y[j] |= (m >> 4) << 6;
        }
    }
}
pub(super) fn unpack_scale4(y: &[u8], j: usize) -> (u8, u8) {
    if j < 4 {
        (y[j] & 63, y[j + 4] & 63)
    } else {
        ((y[j + 4] & 15) | ((y[j - 4] >> 6) << 4), (y[j + 4] >> 4) | ((y[j] >> 6) << 4))
    }
}
