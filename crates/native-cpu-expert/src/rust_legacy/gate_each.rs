//! Per-row callbacks of the legacy planar path (gate_each, down_each) that hand each result to a pool writer, plus
//! whole_single, the one-token whole-expert fallback with its scratch.

use super::{
    ActQ, FF, GateUpOut, MAX_ROWS, PlanarActivation, SingleScratch, act_refs, down_row, gate_up_pair,
    oracle_q8_zero_enabled, silu,
};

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
    let aa = act_refs(a, &empty);
    let n = a.len();
    let mut g = [0.0; MAX_ROWS];
    let mut u = g;
    for r in r0..r1 {
        gate_up_pair(blob, r, &aa[..n], GateUpOut { g: &mut g[..n], u: &mut u[..n] }, false);
        for t in 0..n {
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
    let aa = act_refs(a, &empty);
    let n = a.len();
    let mut v = [0.0; MAX_ROWS];
    for r in r0..r1 {
        down_row(blob, r, &aa[..n], &mut v[..n], false);
        for t in 0..n {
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
        gate_up_pair(blob, r, &[&a.0], GateUpOut { g: &mut g, u: &mut u }, oracle);
        s.ff[r] = silu(g[0], u[0]);
    }
    s.a2.quantize(&s.ff).expect("admitted legacy whole geometry");
    for (r, o) in out.iter_mut().enumerate() {
        down_row(blob, r, &[&s.a2.0], &mut g, oracle);
        *o = g[0];
    }
}
