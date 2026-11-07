//! The scale search over grid-candidate level assignments shared by the IQ2_XS, IQ2_S and IQ3 blocks.

#[allow(unused_imports)]
use super::*;

/// One block as the search sees it: sign-folded magnitudes, weights and their square roots.
pub(super) struct Folded<'a, const N: usize> {
    pub(super) xv: &'a [f32; N],
    pub(super) w: &'a [f32; N],
    pub(super) wa: &'a [f32; N],
}
/// The trial inverse scales `(center + is * step) / max` for `is` in `-tries..=tries`; `top` bounds the levels.
pub(super) struct Plan {
    pub(super) center: f32,
    pub(super) step: f32,
    pub(super) tries: i32,
    pub(super) top: i32,
}
/// Levels, per-group on-grid flags and scale of the best trial.
pub(super) struct Fit<const N: usize, const K: usize> {
    pub(super) l: [i8; N],
    pub(super) on: [bool; K],
    pub(super) scale: f32,
}
/// Tries every inverse scale of the plan and keeps the assignment with the best weighted fit.
pub(super) fn search_scale<const N: usize, const K: usize>(
    g: &Grid,
    b: &Folded<N>,
    max: f32,
    plan: &Plan,
    on: [bool; K],
) -> Fit<N, K> {
    let mut fit = Fit { l: [0; N], on, scale: max / plan.center };
    let mut best = 0.0;
    for is in -plan.tries..=plan.tries {
        let inv = (plan.center + is as f32 * plan.step) / max;
        let mut aux = [0i8; N];
        let mut ao = [true; K];
        quant_candidates(g, inv, b.xv, b.wa, 1.0 / inv, &mut aux, plan.top, &mut ao);
        let (sx, s2) = totals(b.xv, b.w, &aux);
        if s2 > 0.0 && sx * sx > best * s2 {
            fit.scale = sx / s2;
            best = fit.scale * sx;
            fit.l = aux;
            fit.on = ao;
        }
    }
    fit
}
/// Re-rounds the groups that missed the grid (all of them when `all_groups`) against the fitted scale and
/// refits the scale to the result.
pub(super) fn refit_off_grid<const N: usize, const K: usize>(
    g: &Grid,
    b: &Folded<N>,
    fit: &mut Fit<N, K>,
    top: i32,
    all_groups: bool,
) {
    if !(fit.on.iter().any(|v| !*v) && fit.scale > 0.0) {
        return;
    }
    let inv = 1.0 / fit.scale;
    for k in 0..K {
        if !all_groups && fit.on[k] {
            continue;
        }
        let at = k * g.dim;
        for j in 0..g.dim {
            fit.l[at + j] = nearest(0.5 * (inv * b.xv[at + j] - 1.0)).clamp(0, top - 1) as i8;
        }
        g.resolve(&mut fit.l[at..at + g.dim], &b.xv[at..at + g.dim], &b.wa[at..at + g.dim], fit.scale);
    }
    let (sx, s2) = totals(b.xv, b.w, &fit.l);
    if s2 > 0.0 {
        fit.scale = sx / s2;
    }
}
