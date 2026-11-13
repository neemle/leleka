//! STRA-338: the block preparation and scale search shared by the IQ2_XS, IQ2_S and IQ3 quantizers.

use super::{CandidateStep, Grid, QuantTarget, nearest, quant_candidates, signs, totals};

/// Sum of squares, accumulated left to right in f32.
pub(in super::super) fn sum_sq(x: &[f32]) -> f32 {
    let mut sum = 0.0;
    for &v in x {
        sum += v * v;
    }
    sum
}

/// The importance weights: imatrix * sqrt(sigma + x^2), or `plain(x)` without an imatrix.
pub(in super::super) fn weights<const N: usize>(
    xb: &[f32],
    qb: Option<&[f32]>,
    sigma: f32,
    plain: impl Fn(f32) -> f32,
) -> [f32; N] {
    std::array::from_fn(|i| qb.map_or(plain(xb[i]), |q| q[i] * (sigma + xb[i] * xb[i]).sqrt()))
}

/// Largest value of a block, the first element winning ties.
pub(in super::super) fn vmax(xv: &[f32]) -> f32 {
    let mut max = xv[0];
    for &v in &xv[1..] {
        if v > max {
            max = v;
        }
    }
    max
}

/// Flips the sign bytes of a block whose scale came out negative (`!s & mask`).
pub(in super::super) fn flip(signs: &mut [u8], mask: u8) {
    for s in signs {
        *s = !*s & mask;
    }
}

/// A block folded to its magnitudes, with its weights, their roots, and the sign bits.
pub(in super::super) struct Block<const N: usize> {
    pub(in super::super) xv: [f32; N],
    pub(in super::super) w: [f32; N],
    pub(in super::super) wa: [f32; N],
    pub(in super::super) sign: [u8; 4],
}

impl<const N: usize> Block<N> {
    pub(in super::super) fn new(xb: &[f32], w: [f32; N], parity: bool) -> Self {
        let wa: [f32; N] = std::array::from_fn(|i| w[i].sqrt());
        let (xv, sign) = signs::<N>(xb, &w, parity);
        Block { xv, w, wa, sign }
    }
}

/// The trial scales of the search: `(centre + is * step) / max` for `is` in -tries..=tries, with `levels` grid levels.
#[derive(Clone, Copy)]
pub(in super::super) struct Trial {
    pub(in super::super) centre: f32,
    pub(in super::super) step: f32,
    pub(in super::super) tries: i32,
    pub(in super::super) levels: i32,
}

/// The best levels found for a block, which of its `G` groups sat on the grid, and the scale.
pub(in super::super) struct Fit<const N: usize, const G: usize> {
    pub(in super::super) l: [i8; N],
    pub(in super::super) on: [bool; G],
    pub(in super::super) scale: f32,
}

/// Tries the scales of `t` and keeps the levels with the best fit; `on` is the group state when none is accepted.
pub(in super::super) fn search_scale<const N: usize, const G: usize>(
    g: &Grid,
    b: &Block<N>,
    max: f32,
    t: Trial,
    on: [bool; G],
) -> Fit<N, G> {
    let mut fit = Fit { l: [0; N], on, scale: max / t.centre };
    let mut best = 0.0;
    for is in -t.tries..=t.tries {
        let inv = (t.centre + is as f32 * t.step) / max;
        let mut aux = [0i8; N];
        let mut ao = [true; G];
        let target = QuantTarget { x: &b.xv, w: &b.wa };
        let step = CandidateStep { inv, scale: 1.0 / inv, max: t.levels };
        quant_candidates(g, target, step, &mut aux, &mut ao);
        let (sx, s2) = totals(&b.xv, &b.w, &aux);
        if s2 > 0.0 && sx * sx > best * s2 {
            fit.scale = sx / s2;
            best = fit.scale * sx;
            fit.l = aux;
            fit.on = ao;
        }
    }
    fit
}

/// Re-quantizes the groups that were off the grid (all of them unless `skip_on`) to their nearest neighbors and
/// refits the scale.
#[allow(clippy::neg_cmp_op_on_partial_ord)]
pub(in super::super) fn fix_groups<const N: usize, const G: usize>(
    g: &Grid,
    b: &Block<N>,
    fit: &mut Fit<N, G>,
    skip_on: bool,
    levels: i32,
) {
    if !fit.on.iter().any(|v| !*v) || !(fit.scale > 0.0) {
        return;
    }
    let inv = 1.0 / fit.scale;
    let dim = g.dim;
    for k in 0..G {
        if skip_on && fit.on[k] {
            continue;
        }
        let at = k * dim;
        for j in 0..dim {
            fit.l[at + j] = nearest(0.5 * (inv * b.xv[at + j] - 1.0)).clamp(0, levels - 1) as i8;
        }
        g.resolve(&mut fit.l[at..at + dim], &b.xv[at..at + dim], &b.wa[at..at + dim], fit.scale);
    }
    let (sx, s2) = totals(&b.xv, &b.w, &fit.l);
    if s2 > 0.0 {
        fit.scale = sx / s2;
    }
}
