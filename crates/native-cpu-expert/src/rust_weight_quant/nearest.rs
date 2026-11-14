//! Shared numeric core of the K-quant searches: round-to-nearest, half-float store/load, the per-block Search
//! record, and the least-squares scale searches qx, q3 and qkx (with its parameter set) used by all quantizers.

use super::{EPS, half, half_rn};

pub(in super::super) fn nearest(x: f32) -> i32 {
    debug_assert!(x.abs() <= 4194303.0);
    let bits = (x + 12582912.0).to_bits();
    (bits & 0x7fffff) as i32 - 0x400000
}
pub(super) fn put_h(y: &mut [u8], at: usize, x: f32) {
    y[at..at + 2].copy_from_slice(&half_rn(x).to_le_bytes());
}
pub(super) fn h(y: &[u8], at: usize) -> f32 {
    half(u16::from_le_bytes([y[at], y[at + 1]]))
}
/// Sum of squares, accumulated left to right in f32.
pub(super) fn sum_sq(x: &[f32]) -> f32 {
    let mut sum = 0.0;
    for &v in x {
        sum += v * v;
    }
    sum
}
/// Per-block (scale, minimum) of a K-quant search, the block weights, and the largest scale and minimum.
pub(super) struct Search<const N: usize> {
    pub(super) scales: [f32; N],
    pub(super) mins: [f32; N],
    pub(super) sw: [f32; N],
    maxs: f32,
    maxm: f32,
}
impl<const N: usize> Search<N> {
    pub(super) fn new() -> Self {
        Search { scales: [0.0; N], mins: [0.0; N], sw: [0.0; N], maxs: 0.0, maxm: 0.0 }
    }
    /// Stores the fit of block `k` and tracks the maxima.
    pub(super) fn record(&mut self, k: usize, d: f32, m: f32) {
        self.scales[k] = d;
        self.mins[k] = m;
        if d > self.maxs {
            self.maxs = d;
        }
        if m > self.maxm {
            self.maxm = m;
        }
    }
    /// The 1/max factors for rounding scales and minima to `levels` steps (0 when the maximum is not positive).
    pub(super) fn factors(&self, levels: f32) -> (f32, f32) {
        let si = if self.maxs > 0.0 { levels / self.maxs } else { 0.0 };
        let mi = if self.maxm > 0.0 { levels / self.maxm } else { 0.0 };
        (si, mi)
    }
    /// maxs / levels and maxm / levels.
    pub(super) fn steps(&self, levels: f32) -> (f32, f32) {
        (self.maxs / levels, self.maxm / levels)
    }
}
pub(super) fn max_signed(x: &[f32]) -> (f32, f32) {
    let (mut a, mut v) = (0.0, 0.0);
    for &f in x {
        if f.abs() > a {
            a = f.abs();
            v = f;
        }
    }
    (a, v)
}
pub(super) fn weight(x: f32, rmse: i32, qw: Option<f32>) -> f32 {
    qw.unwrap_or_else(|| match rmse {
        1 => x * x,
        2 => 1.0,
        3 => x.abs(),
        _ => x.abs().sqrt(),
    })
}
pub(in super::super) fn qx(x: &[f32], nmax: i32, l: &mut [i8], mut rmse: i32, qw: Option<&[f32]>) -> f32 {
    let (amax, max) = max_signed(x);
    if amax < EPS {
        l.fill(0);
        return 0.0;
    }
    let inv = -(nmax as f32) / max;
    if rmse == 0 {
        qx_levels(x, nmax, l, inv);
        return 1.0 / inv;
    }
    let early = rmse < 0;
    if early {
        rmse = -rmse;
    }
    qx_levels(x, nmax, l, inv);
    let (sx, s2) = qx_sums(x, nmax, inv, rmse, qw);
    let scale = if s2 != 0.0 { sx / s2 } else { 0.0 };
    if early {
        return if s2 > 0.0 { 0.5 * (scale + 1.0 / inv) } else { 1.0 / inv };
    }
    qx_search(x, nmax, l, (max, rmse, qw), QxStart { scale, sx })
}
/// The levels `nmax + clamp(round(inv * x))` as stored in `l`.
fn qx_levels(x: &[f32], nmax: i32, l: &mut [i8], inv: f32) {
    for (&x, l) in x.iter().zip(l) {
        *l = (nmax + nearest(inv * x).clamp(-nmax, nmax - 1)) as i8;
    }
}
/// The weighted sums (sum w*x*q, sum w*q*q) of the levels at `inv`.
fn qx_sums(x: &[f32], nmax: i32, inv: f32, rmse: i32, qw: Option<&[f32]>) -> (f32, f32) {
    let (mut sx, mut s2) = (0.0, 0.0);
    for i in 0..x.len() {
        let q = nearest(inv * x[i]).clamp(-nmax, nmax - 1);
        let w = weight(x[i], rmse, qw.map(|w| w[i]));
        sx += w * x[i] * q as f32;
        s2 += w * q as f32 * q as f32;
    }
    (sx, s2)
}
/// The scale of the first fit and its weighted sum `sx`, which the search tries to beat.
#[derive(Clone, Copy)]
struct QxStart {
    scale: f32,
    sx: f32,
}
/// Tries the 18 other scales -(nmax + 0.1 * is) / max and keeps the levels of the best fit; `fit` is (max, rmse, qw).
fn qx_search(x: &[f32], nmax: i32, l: &mut [i8], fit: (f32, i32, Option<&[f32]>), start: QxStart) -> f32 {
    let (max, rmse, qw) = fit;
    let QxStart { mut scale, sx } = start;
    let mut best = scale * sx;
    for is in (-9..=9).filter(|&is| is != 0) {
        let inv = -(nmax as f32 + 0.1 * is as f32) / max;
        let (sx, s2) = qx_sums(x, nmax, inv, rmse, qw);
        if s2 > 0.0 && sx * sx > best * s2 {
            qx_levels(x, nmax, l, inv);
            scale = sx / s2;
            best = scale * sx;
        }
    }
    scale
}
pub(super) fn q3(x: &[f32], l: &mut [i8]) -> f32 {
    let (a, max) = max_signed(x);
    if a < EPS {
        l.fill(0);
        return 0.0;
    }
    let inv = -4.0 / max;
    let (mut sx, mut s2) = (0.0, 0.0);
    for i in 0..x.len() {
        let q = nearest(inv * x[i]).clamp(-4, 3);
        l[i] = q as i8;
        let w = x[i] * x[i];
        sx += w * x[i] * q as f32;
        s2 += w * q as f32 * q as f32;
    }
    for _ in 0..5 {
        if q3_pass(x, l, &mut sx, &mut s2) == 0 {
            break;
        }
    }
    for l in l {
        *l += 4;
    }
    if s2 > 0.0 { sx / s2 } else { 0.0 }
}
/// One sweep moving single levels while the fit improves; the number of levels changed.
fn q3_pass(x: &[f32], l: &mut [i8], sx: &mut f32, s2: &mut f32) -> i32 {
    let mut changed = 0;
    for i in 0..x.len() {
        if let Some((q, tx, t2)) = q3_move(x[i], l[i], *sx, *s2) {
            l[i] = q;
            *sx = tx;
            *s2 = t2;
            changed += 1;
        }
    }
    changed
}
/// The new level and sums when changing the level `li` of `xi` improves the fit.
#[allow(clippy::neg_cmp_op_on_partial_ord)]
fn q3_move(xi: f32, li: i8, sx: f32, s2: f32) -> Option<(i8, f32, f32)> {
    let w = xi * xi;
    let mut tx = sx - w * xi * li as f32;
    if !(tx > 0.0) {
        return None;
    }
    let mut t2 = s2 - w * li as f32 * li as f32;
    let q = nearest(xi * t2 / tx).clamp(-4, 3);
    if q == li as i32 {
        return None;
    }
    tx += w * xi * q as f32;
    t2 += w * q as f32 * q as f32;
    if t2 > 0.0 && tx * tx * s2 > sx * sx * t2 { Some((q as i8, tx, t2)) } else { None }
}
/// qkx2/qkx3 have the same search tree; qkx3 differs in max<=min and implicit x^2 weights.
pub(super) fn qkx(x: &[f32], nmax: i32, w: &[f32], l: &mut [u8], p: Qkx) -> (f32, f32) {
    let (mut min, max, sw, sx) = qkx_stats(x, w);
    if (p.third && max <= min) || (!p.third && max == min) {
        l.fill(0);
        return (0.0, -min);
    }
    let inv = nmax as f32 / (max - min);
    let mut scale = 1.0 / inv;
    qkx_fill(x, l, nmax, inv, min);
    let mut best = qkx_error(x, w, l, Affine { scale, min }, p.mad);
    let mut aux = [0u8; 32];
    for is in 0..=p.nstep {
        let inv = (p.rmin + p.rdelta * is as f32 + nmax as f32) / (max - min);
        let (sl, sl2, sxl) = qkx_trial(x, w, &mut aux, LevelMap { nmax, inv, min });
        let det = sw * sl2 - sl * sl;
        if det > 0.0 {
            let (ds, dm) = qkx_solve([sw, sx, sl, sl2, sxl], det);
            let error = qkx_error(x, w, &aux, Affine { scale: ds, min: dm }, p.mad);
            if error < best {
                l.copy_from_slice(&aux[..x.len()]);
                best = error;
                scale = ds;
                min = dm;
            }
        }
    }
    (scale, -min)
}
/// The search parameters of qkx: the first step offset and the step size, the number of steps, whether the error is
/// absolute (not squared), and the qkx3 variant.
#[derive(Clone, Copy)]
pub(super) struct Qkx {
    pub(super) rmin: f32,
    pub(super) rdelta: f32,
    pub(super) nstep: i32,
    pub(super) mad: bool,
    pub(super) third: bool,
}
impl Qkx {
    /// The importance-weighted search of the imatrix quantizers (qkx3).
    pub(super) const WEIGHTED: Qkx = Qkx { rmin: -0.9, rdelta: 0.05, nstep: 36, mad: false, third: true };
}
/// (min clamped to <= 0, max, sum w, sum w*x) of the block.
fn qkx_stats(x: &[f32], w: &[f32]) -> (f32, f32, f32, f32) {
    let (mut min, mut max) = (x[0], x[0]);
    let (mut sw, mut sx) = (w[0], w[0] * x[0]);
    for i in 1..x.len() {
        if x[i] < min {
            min = x[i];
        }
        if x[i] > max {
            max = x[i];
        }
        sw += w[i];
        sx += w[i] * x[i];
    }
    if min > 0.0 {
        min = 0.0;
    }
    (min, max, sw, sx)
}
fn qkx_fill(x: &[f32], l: &mut [u8], nmax: i32, inv: f32, min: f32) {
    for i in 0..x.len() {
        l[i] = nearest(inv * (x[i] - min)).clamp(0, nmax) as u8;
    }
}
/// The affine map `scale * q + min` from levels back to values.
#[derive(Clone, Copy)]
struct Affine {
    scale: f32,
    min: f32,
}
/// Weighted error of the levels `q` against `x` under the affine map `map`.
fn qkx_error(x: &[f32], w: &[f32], q: &[u8], map: Affine, mad: bool) -> f32 {
    let Affine { scale, min } = map;
    let mut error = 0.0;
    for i in 0..x.len() {
        let diff = scale * q[i] as f32 + min - x[i];
        error += w[i] * if mad { diff.abs() } else { diff * diff };
    }
    error
}
/// How values become levels in a qkx trial: `round(inv * (x - min))` clamped to `0..=nmax`.
#[derive(Clone, Copy)]
struct LevelMap {
    nmax: i32,
    inv: f32,
    min: f32,
}
/// Quantizes into `aux` under `map`; the sums (sum w*q, sum w*q*q, sum w*q*x).
fn qkx_trial(x: &[f32], w: &[f32], aux: &mut [u8; 32], map: LevelMap) -> (f32, f32, f32) {
    let LevelMap { nmax, inv, min } = map;
    let (mut sl, mut sl2, mut sxl) = (0.0, 0.0, 0.0);
    for i in 0..x.len() {
        let q = nearest(inv * (x[i] - min)).clamp(0, nmax);
        aux[i] = q as u8;
        sl += w[i] * q as f32;
        sl2 += w[i] * q as f32 * q as f32;
        sxl += w[i] * q as f32 * x[i];
    }
    (sl, sl2, sxl)
}
/// Scale and (non-positive) minimum of the least-squares fit; `sums` is [sw, sx, sl, sl2, sxl].
fn qkx_solve(sums: [f32; 5], det: f32) -> (f32, f32) {
    let [sw, sx, sl, sl2, sxl] = sums;
    let ds = (sw * sxl - sx * sl) / det;
    let dm = (sl2 * sx - sl * sxl) / det;
    if dm > 0.0 { (sxl / sl2, 0.0) } else { (ds, dm) }
}
