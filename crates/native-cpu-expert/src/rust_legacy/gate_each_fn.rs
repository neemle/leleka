//! Moved out of the parent module by STRA-338: fn gate_each, fn down_each, impl Default_for_SingleScratch, fn whole_single.

#[allow(unused_imports)]
use super::*;

// Disjoint row cells are written by the pool callback; it never creates an
// overlapping mutable whole-row slice while another worker owns another range.
pub(in super::super) fn gate_each(
    blob: &[u8],
    a: &[&PlanarActivation],
    r0: usize,
    r1: usize,
    mut write: impl FnMut(usize, usize, f32),
) {
    let empty = ActQ::default();
    let mut aa = [&empty; MAX_ROWS];
    for t in 0..a.len() {
        aa[t] = &a[t].0;
    }
    let mut g = [0.0; MAX_ROWS];
    let mut u = g;
    for r in r0..r1 {
        row(
            &blob[(2 * r) * 640..(2 * r + 1) * 640],
            &blob[GU_SCALES + 2 * r * 80..GU_SCALES + (2 * r + 1) * 80],
            &aa[..a.len()],
            &mut g[..a.len()],
            false,
        );
        row(
            &blob[(2 * r + 1) * 640..(2 * r + 2) * 640],
            &blob[GU_SCALES + (2 * r + 1) * 80..GU_SCALES + (2 * r + 2) * 80],
            &aa[..a.len()],
            &mut u[..a.len()],
            false,
        );
        for t in 0..a.len() {
            write(t, r, silu(g[t], u[t]));
        }
    }
}
pub(in super::super) fn down_each(
    blob: &[u8],
    a: &[&PlanarActivation],
    r0: usize,
    r1: usize,
    mut write: impl FnMut(usize, usize, f32),
) {
    let empty = ActQ::default();
    let mut aa = [&empty; MAX_ROWS];
    for t in 0..a.len() {
        aa[t] = &a[t].0;
    }
    let mut v = [0.0; MAX_ROWS];
    for r in r0..r1 {
        row(
            &blob[D_CODES + r * 160..D_CODES + (r + 1) * 160],
            &blob[D_SCALES + r * 20..D_SCALES + (r + 1) * 20],
            &aa[..a.len()],
            &mut v[..a.len()],
            false,
        );
        for t in 0..a.len() {
            write(t, r, v[t]);
        }
    }
}
impl Default for SingleScratch {
    fn default() -> Self {
        Self { _a1: ActQ::default(), a2: PlanarActivation::default(), ff: [0.0; FF] }
    }
}
pub(in super::super) fn whole_single(blob: &[u8], a: &PlanarActivation, out: &mut [f32], s: &mut SingleScratch) {
    let oracle = oracle_q8_zero_enabled();
    let mut g = [0.0];
    let mut u = [0.0];
    for r in 0..FF {
        row(
            &blob[(2 * r) * 640..(2 * r + 1) * 640],
            &blob[GU_SCALES + 2 * r * 80..GU_SCALES + (2 * r + 1) * 80],
            &[&a.0],
            &mut g,
            oracle,
        );
        row(
            &blob[(2 * r + 1) * 640..(2 * r + 2) * 640],
            &blob[GU_SCALES + (2 * r + 1) * 80..GU_SCALES + (2 * r + 2) * 80],
            &[&a.0],
            &mut u,
            oracle,
        );
        s.ff[r] = silu(g[0], u[0]);
    }
    s.a2.quantize(&s.ff).expect("admitted legacy whole geometry");
    for (r, o) in out.iter_mut().enumerate() {
        row(
            &blob[D_CODES + r * 160..D_CODES + (r + 1) * 160],
            &blob[D_SCALES + r * 20..D_SCALES + (r + 1) * 20],
            &[&s.a2.0],
            &mut g,
            oracle,
        );
        *o = g[0];
    }
}
