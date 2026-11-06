//! Moved out of the parent module by STRA-338: fn best_fp4, fn fp4, fn ternary, fn pack_k2, fn q2k, fn pack_scale3 ....

#[allow(unused_imports)]
use super::*;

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
fn ternary_tq2(x: &[f32], y: &mut [u8], a: f32, inv: f32) {
    put_h(y, 64, a);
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
/// One base-3 byte of TQ1_0: `digits` trits taken `step` apart from `x[start + j]`, scaled to eight bits.
fn ternary_tq1_byte(x: &[f32], inv: f32, start: usize, step: usize, j: usize) -> u8 {
    let digits = if start == 240 { 4 } else { 5 };
    let mut q = 0u16;
    for k in 0..digits {
        q = q * 3 + ((x[start + k * step + j] * inv).round() as i32 + 1) as u16;
    }
    if start == 240 {
        q *= 3;
    }
    ((q * 256 + 242) / 243) as u8
}
fn ternary_tq1(x: &[f32], y: &mut [u8], a: f32, inv: f32) {
    put_h(y, 52, a);
    for (start, step, out, n) in [(0, 32, 0, 32), (160, 16, 32, 16), (240, 4, 48, 4)] {
        for j in 0..n {
            y[out + j] = ternary_tq1_byte(x, inv, start, step, j);
        }
    }
}
pub(super) fn ternary(kind: Kind, x: &[f32], y: &mut [u8]) {
    let (a, _) = max_signed(x);
    let inv = if a != 0.0 { 1.0 / a } else { 0.0 };
    if kind == Kind::Tq2 {
        ternary_tq2(x, y, a, inv);
    } else {
        ternary_tq1(x, y, a, inv);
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
/// The sixteen 16-element sub-block fits of a Q2_K block: scales, minimums, weight sums and their maxima.
struct Q2Fit {
    l: [u8; 256],
    scales: [f32; 16],
    mins: [f32; 16],
    sw: [f32; 16],
    maxs: f32,
    maxm: f32,
}
fn q2_weights(xb: &[f32], qw: Option<&[f32]>, k: usize, sigma: f32) -> [f32; 16] {
    std::array::from_fn(|j| if let Some(q) = qw { q[k * 16 + j] * (sigma + xb[j] * xb[j]).sqrt() } else { xb[j].abs() })
}
fn q2_subfit(xb: &[f32], w: &[f32; 16], l: &mut [u8], weighted: bool) -> (f32, f32) {
    if weighted { qkx(xb, 3, w, l, -0.9, 0.05, 36, false, true) } else { qkx(xb, 3, w, l, -0.5, 0.1, 15, true, false) }
}
fn q2_fit_blocks(x: &[f32], qw: Option<&[f32]>, sigma: f32) -> Q2Fit {
    let mut f = Q2Fit { l: [0; 256], scales: [0.0; 16], mins: [0.0; 16], sw: [0.0; 16], maxs: 0.0, maxm: 0.0 };
    for k in 0..16 {
        let xb = &x[k * 16..k * 16 + 16];
        let w = q2_weights(xb, qw, k, sigma);
        for &v in &w {
            f.sw[k] += v;
        }
        let (d, m) = q2_subfit(xb, &w, &mut f.l[k * 16..k * 16 + 16], qw.is_some());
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
/// The 4-bit scale and minimum codes of the sixteen sub-blocks, with the super-block scale and minimum.
fn q2_scale_codes(f: &Q2Fit, weighted: bool) -> ([u8; 16], [u8; 16], f32, f32) {
    let mut ls = [0u8; 16];
    let mut lm = ls;
    if weighted {
        let d = qp(&f.scales, 15, &mut ls, &f.sw);
        let m = qp(&f.mins, 15, &mut lm, &f.sw);
        return (ls, lm, d, m);
    }
    let si = if f.maxs > 0.0 { 15.0 / f.maxs } else { 0.0 };
    let mi = if f.maxm > 0.0 { 15.0 / f.maxm } else { 0.0 };
    for k in 0..16 {
        ls[k] = nearest(si * f.scales[k]) as u8;
        lm[k] = nearest(mi * f.mins[k]) as u8;
    }
    (ls, lm, f.maxs / 15.0, f.maxm / 15.0)
}
/// Re-derives the levels against the stored (half-rounded) scale and minimum of every sub-block.
fn q2_requantize(x: &[f32], y: &[u8], l: &mut [u8; 256]) {
    let d = h(y, 80);
    let m = h(y, 82);
    for k in 0..16 {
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
pub(super) fn q2k(x: &[f32], y: &mut [u8], qw: Option<&[f32]>) {
    let sigma = sum_squares(x) / 256.0;
    let mut f = q2_fit_blocks(x, qw, sigma);
    let (ls, lm, d, m) = q2_scale_codes(&f, qw.is_some());
    put_h(y, 80, d);
    put_h(y, 82, m);
    for (k, (&s, &m)) in ls.iter().zip(&lm).enumerate() {
        y[k] = s | (m << 4);
    }
    q2_requantize(x, y, &mut f.l);
    pack_k2(&f.l, &mut y[16..80]);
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
/// The sixteen 16-element sub-block scales of a Q3_K block, their weight sums and the largest-magnitude scale.
struct Q3Fit {
    l: [i8; 256],
    scales: [f32; 16],
    sw: [f32; 16],
    maxs: f32,
}
/// The scale of one sub-block and the sum of its weights (zero without an imatrix).
fn q3_subfit(xb: &[f32], qw: Option<&[f32]>, k: usize, sigma: f32, l: &mut [i8]) -> (f32, f32) {
    let Some(q) = qw else {
        return (q3(xb, l), 0.0);
    };
    let w: [f32; 16] = std::array::from_fn(|j| q[k * 16 + j] * (sigma + xb[j] * xb[j]).sqrt());
    let mut sw = 0.0;
    for &v in &w {
        sw += v;
    }
    (qx(xb, 4, l, 1, Some(&w)), sw)
}
fn q3k_fit_blocks(x: &[f32], qw: Option<&[f32]>, sigma: f32) -> Q3Fit {
    let mut f = Q3Fit { l: [0; 256], scales: [0.0; 16], sw: [0.0; 16], maxs: 0.0 };
    let mut amax = 0.0;
    for k in 0..16 {
        let xb = &x[k * 16..k * 16 + 16];
        (f.scales[k], f.sw[k]) = q3_subfit(xb, qw, k, sigma, &mut f.l[k * 16..k * 16 + 16]);
        if f.scales[k].abs() > amax {
            amax = f.scales[k].abs();
            f.maxs = f.scales[k];
        }
    }
    f
}
/// The 6-bit scale codes of the sixteen sub-blocks and the super-block scale.
fn q3k_scale_codes(f: &Q3Fit, weighted: bool) -> ([i8; 16], f32) {
    let mut ls = [0i8; 16];
    let d = if weighted {
        qx(&f.scales, 32, &mut ls, 1, Some(&f.sw))
    } else if f.maxs != 0.0 {
        let inv = -32.0 / f.maxs;
        for (code, &scale) in ls.iter_mut().zip(&f.scales) {
            *code = (nearest(inv * scale).clamp(-32, 31) + 32) as i8;
        }
        1.0 / inv
    } else {
        0.0
    };
    (ls, d)
}
/// Re-derives the levels against the stored (half-rounded) scale of every sub-block.
fn q3k_requantize(x: &[f32], y: &[u8], l: &mut [i8; 256]) {
    let d = h(y, 108);
    for k in 0..16 {
        let ds = d * unpack_scale3(&y[96..108], k) as f32;
        if ds != 0.0 {
            for j in 0..16 {
                l[k * 16 + j] = (nearest(x[k * 16 + j] / ds).clamp(-4, 3) + 4) as i8;
            }
        }
    }
}
/// The high bit of every level goes to the 32-byte mask, the low two bits are packed like Q2_K.
fn q3k_pack_levels(l: &[i8; 256], y: &mut [u8]) {
    y[..32].fill(0);
    let mut low = [0u8; 256];
    for j in 0..256 {
        let mut level = l[j];
        if level > 3 {
            y[j % 32] |= 1 << (j / 32);
            level -= 4;
        }
        low[j] = level as u8;
    }
    pack_k2(&low, &mut y[32..96]);
}
pub(super) fn q3k(x: &[f32], y: &mut [u8], qw: Option<&[f32]>) {
    let sigma = 2.0 * sum_squares(x) / 256.0;
    let mut f = q3k_fit_blocks(x, qw, sigma);
    let (ls, d) = q3k_scale_codes(&f, qw.is_some());
    pack_scale3(&ls, &mut y[96..108]);
    put_h(y, 108, d);
    q3k_requantize(x, y, &mut f.l);
    q3k_pack_levels(&f.l, y);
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
