//! Planar Q2 row walkers for the pool (gate/up and down, one callback per cell) and the single-token whole expert.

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
    let aa = activation_refs(a.iter().copied(), &empty);
    let mut g = [0.0; MAX_ROWS];
    let mut u = g;
    for r in r0..r1 {
        gate_row(blob, r, &aa[..a.len()], &mut g[..a.len()], false);
        up_row(blob, r, &aa[..a.len()], &mut u[..a.len()], false);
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
    let aa = activation_refs(a.iter().copied(), &empty);
    let mut v = [0.0; MAX_ROWS];
    for r in r0..r1 {
        down_row(blob, r, &aa[..a.len()], &mut v[..a.len()], false);
        for (t, cell) in v[..a.len()].iter().enumerate() {
            write(t, r, *cell);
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
        gate_row(blob, r, &[&a.0], &mut g, oracle);
        up_row(blob, r, &[&a.0], &mut u, oracle);
        s.ff[r] = silu(g[0], u[0]);
    }
    s.a2.quantize(&s.ff).expect("admitted legacy whole geometry");
    for (r, o) in out.iter_mut().enumerate() {
        down_row(blob, r, &[&s.a2.0], &mut g, oracle);
        *o = g[0];
    }
}
