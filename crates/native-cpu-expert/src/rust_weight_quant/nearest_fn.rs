//! Moved out of the parent module by STRA-338: fn nearest, fn put_h, fn h, fn max_signed, fn weight, fn qx ....

#[allow(unused_imports)]
use super::*;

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
/// Sum of squares in element order.
pub(in super::super) fn sum_squares(x: &[f32]) -> f32 {
    let mut sum = 0.0;
    for &v in x {
        sum += v * v;
    }
    sum
}
pub(super) fn weight(x: f32, rmse: i32, qw: Option<f32>) -> f32 {
    qw.unwrap_or_else(|| match rmse {
        1 => x * x,
        2 => 1.0,
        3 => x.abs(),
        _ => x.abs().sqrt(),
    })
}
/// The running weighted sums `sum(w*x*q)` and `sum(w*q*q)` of a level assignment.
#[derive(Clone, Copy)]
pub(super) struct Sums {
    pub(super) sx: f32,
    pub(super) s2: f32,
}
/// One signed-level fit: the block, the largest level magnitude, the weighting rule and the optional weights.
struct SignedFit<'a> {
    x: &'a [f32],
    nmax: i32,
    rmse: i32,
    qw: Option<&'a [f32]>,
}
impl SignedFit<'_> {
    fn level(&self, inv: f32, i: usize) -> i32 {
        nearest(inv * self.x[i]).clamp(-self.nmax, self.nmax - 1)
    }
    fn weight_at(&self, i: usize) -> f32 {
        weight(self.x[i], self.rmse, self.qw.map(|w| w[i]))
    }
    fn assign_levels(&self, inv: f32, l: &mut [i8]) {
        for (i, l) in l.iter_mut().enumerate().take(self.x.len()) {
            *l = (self.nmax + self.level(inv, i)) as i8;
        }
    }
    fn sums(&self, inv: f32) -> Sums {
        let (mut sx, mut s2) = (0.0, 0.0);
        for i in 0..self.x.len() {
            let q = self.level(inv, i);
            let w = self.weight_at(i);
            sx += w * self.x[i] * q as f32;
            s2 += w * q as f32 * q as f32;
        }
        Sums { sx, s2 }
    }
    fn search_scale(&self, l: &mut [i8], max: f32, start: f32, first: Sums) -> f32 {
        let mut scale = start;
        let mut best = scale * first.sx;
        for is in -9..=9 {
            if is == 0 {
                continue;
            }
            let inv = -(self.nmax as f32 + 0.1 * is as f32) / max;
            let Sums { sx, s2 } = self.sums(inv);
            if s2 > 0.0 && sx * sx > best * s2 {
                self.assign_levels(inv, l);
                scale = sx / s2;
                best = scale * sx;
            }
        }
        scale
    }
}
pub(in super::super) fn qx(x: &[f32], nmax: i32, l: &mut [i8], mut rmse: i32, qw: Option<&[f32]>) -> f32 {
    let (amax, max) = max_signed(x);
    if amax < EPS {
        l.fill(0);
        return 0.0;
    }
    let inv = -(nmax as f32) / max;
    if rmse == 0 {
        return qx_direct(x, nmax, l, inv);
    }
    let early = rmse < 0;
    if early {
        rmse = -rmse;
    }
    let fit = SignedFit { x, nmax, rmse, qw };
    fit.assign_levels(inv, l);
    let first = fit.sums(inv);
    let scale = if first.s2 != 0.0 { first.sx / first.s2 } else { 0.0 };
    if early {
        return if first.s2 > 0.0 { 0.5 * (scale + 1.0 / inv) } else { 1.0 / inv };
    }
    fit.search_scale(l, max, scale, first)
}
fn qx_direct(x: &[f32], nmax: i32, l: &mut [i8], inv: f32) -> f32 {
    for (&x, l) in x.iter().zip(l) {
        *l = (nmax + nearest(inv * x).clamp(-nmax, nmax - 1)) as i8;
    }
    1.0 / inv
}
fn q3_start(x: &[f32], l: &mut [i8], inv: f32) -> Sums {
    let (mut sx, mut s2) = (0.0, 0.0);
    for i in 0..x.len() {
        let q = nearest(inv * x[i]).clamp(-4, 3);
        l[i] = q as i8;
        let w = x[i] * x[i];
        sx += w * x[i] * q as f32;
        s2 += w * q as f32 * q as f32;
    }
    Sums { sx, s2 }
}
/// Moves element `i` to its best level when that raises the objective; returns the new sums when it moved.
fn q3_move(x: &[f32], l: &mut [i8], i: usize, s: Sums) -> Option<Sums> {
    let w = x[i] * x[i];
    let mut tx = s.sx - w * x[i] * l[i] as f32;
    if tx > 0.0 {
        let mut t2 = s.s2 - w * l[i] as f32 * l[i] as f32;
        let q = nearest(x[i] * t2 / tx).clamp(-4, 3);
        if q != l[i] as i32 {
            tx += w * x[i] * q as f32;
            t2 += w * q as f32 * q as f32;
            if t2 > 0.0 && tx * tx * s.s2 > s.sx * s.sx * t2 {
                l[i] = q as i8;
                return Some(Sums { sx: tx, s2: t2 });
            }
        }
    }
    None
}
fn q3_pass(x: &[f32], l: &mut [i8], mut s: Sums) -> (Sums, usize) {
    let mut changed = 0;
    for i in 0..x.len() {
        if let Some(moved) = q3_move(x, l, i, s) {
            s = moved;
            changed += 1;
        }
    }
    (s, changed)
}
fn q3_refine(x: &[f32], l: &mut [i8], mut s: Sums) -> Sums {
    for _ in 0..5 {
        let (next, changed) = q3_pass(x, l, s);
        s = next;
        if changed == 0 {
            break;
        }
    }
    s
}
pub(super) fn q3(x: &[f32], l: &mut [i8]) -> f32 {
    let (a, max) = max_signed(x);
    if a < EPS {
        l.fill(0);
        return 0.0;
    }
    let inv = -4.0 / max;
    let start = q3_start(x, l, inv);
    let s = q3_refine(x, l, start);
    for l in l {
        *l += 4;
    }
    if s.s2 > 0.0 { s.sx / s.s2 } else { 0.0 }
}
/// The block to fit with `qkx`: values, weights, the largest level and whether the error is absolute or squared.
struct MinMaxFit<'a> {
    x: &'a [f32],
    w: &'a [f32],
    nmax: i32,
    mad: bool,
}
/// Weighted sums of one level trial: `sum(w*q)`, `sum(w*q*q)` and `sum(w*q*x)`.
struct TrialSums {
    sl: f32,
    sl2: f32,
    sxl: f32,
}
impl MinMaxFit<'_> {
    fn penalty(&self, diff: f32) -> f32 {
        if self.mad { diff.abs() } else { diff * diff }
    }
    /// Smallest value, largest value, `sum(w)` and `sum(w*x)`.
    fn scan(&self) -> (f32, f32, f32, f32) {
        let (x, w) = (self.x, self.w);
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
        (min, max, sw, sx)
    }
    /// Writes the plain levels for `inv` and returns the error of that assignment.
    fn assign_levels(&self, l: &mut [u8], inv: f32, scale: f32, min: f32) -> f32 {
        let (x, w) = (self.x, self.w);
        let mut best = 0.0;
        for i in 0..x.len() {
            l[i] = nearest(inv * (x[i] - min)).clamp(0, self.nmax) as u8;
            let diff = scale * l[i] as f32 + min - x[i];
            best += w[i] * self.penalty(diff);
        }
        best
    }
    fn trial_levels(&self, aux: &mut [u8], inv: f32, min: f32) -> TrialSums {
        let (x, w) = (self.x, self.w);
        let (mut sl, mut sl2, mut sxl) = (0.0, 0.0, 0.0);
        for i in 0..x.len() {
            let q = nearest(inv * (x[i] - min)).clamp(0, self.nmax);
            aux[i] = q as u8;
            sl += w[i] * q as f32;
            sl2 += w[i] * q as f32 * q as f32;
            sxl += w[i] * q as f32 * x[i];
        }
        TrialSums { sl, sl2, sxl }
    }
    fn trial_error(&self, aux: &[u8], ds: f32, dm: f32) -> f32 {
        let (x, w) = (self.x, self.w);
        let mut error = 0.0;
        for i in 0..x.len() {
            let diff = ds * aux[i] as f32 + dm - x[i];
            error += w[i] * self.penalty(diff);
        }
        error
    }
}
/// Least-squares scale and minimum of a level trial, or `None` when the system is singular.
fn solve_trial(sw: f32, sx: f32, t: &TrialSums) -> Option<(f32, f32)> {
    let det = sw * t.sl2 - t.sl * t.sl;
    if det > 0.0 {
        let mut ds = (sw * t.sxl - sx * t.sl) / det;
        let mut dm = (t.sl2 * sx - t.sl * t.sxl) / det;
        if dm > 0.0 {
            dm = 0.0;
            ds = t.sxl / t.sl2;
        }
        Some((ds, dm))
    } else {
        None
    }
}
/// The inverse-scale trials of `qkx`: first offset, step and count.
struct Steps {
    rmin: f32,
    rdelta: f32,
    nstep: i32,
}
impl MinMaxFit<'_> {
    fn search(&self, l: &mut [u8], steps: Steps, third: bool) -> (f32, f32) {
        let (mut min, max, sw, sx) = self.scan();
        if min > 0.0 {
            min = 0.0;
        }
        if (third && max <= min) || (!third && max == min) {
            l.fill(0);
            return (0.0, -min);
        }
        let inv = self.nmax as f32 / (max - min);
        let mut scale = 1.0 / inv;
        let mut best = self.assign_levels(l, inv, scale, min);
        let mut aux = [0u8; 32];
        for is in 0..=steps.nstep {
            let inv = (steps.rmin + steps.rdelta * is as f32 + self.nmax as f32) / (max - min);
            let trial = self.trial_levels(&mut aux, inv, min);
            let Some((ds, dm)) = solve_trial(sw, sx, &trial) else { continue };
            let error = self.trial_error(&aux, ds, dm);
            if error < best {
                l.copy_from_slice(&aux[..self.x.len()]);
                best = error;
                scale = ds;
                min = dm;
            }
        }
        (scale, -min)
    }
}
/// qkx2/qkx3 have the same search tree; qkx3 differs in max<=min and implicit x^2 weights.
pub(super) fn qkx(
    x: &[f32],
    nmax: i32,
    w: &[f32],
    l: &mut [u8],
    rmin: f32,
    rdelta: f32,
    nstep: i32,
    mad: bool,
    third: bool,
) -> (f32, f32) {
    MinMaxFit { x, w, nmax, mad }.search(l, Steps { rmin, rdelta, nstep }, third)
}
