//! STRA-338 size4: the row-pair helpers shared by the legacy planar entry points (`gate_each`, `down_each`,
//! `whole_single`, `gate_up_rows`, `down_rows`, `expert_quantized`).

use super::{ActQ, D_CODES, D_SCALES, GU_SCALES, MAX_ROWS, PlanarActivation, row};

/// The per-token `ActQ` references of `a` (unused slots point at `empty`).
pub(super) fn act_refs<'a>(a: &'a [&PlanarActivation], empty: &'a ActQ) -> [&'a ActQ; MAX_ROWS] {
    let mut aa = [empty; MAX_ROWS];
    for t in 0..a.len() {
        aa[t] = &a[t].0;
    }
    aa
}
/// The gate and up output slices of a row pair, one value per token.
pub(super) struct GateUpOut<'a> {
    pub(super) g: &'a mut [f32],
    pub(super) u: &'a mut [f32],
}
/// Gate (`out.g`) and up (`out.u`) dot products of row pair `r` against the activations `aa`.
pub(super) fn gate_up_pair(blob: &[u8], r: usize, aa: &[&ActQ], out: GateUpOut<'_>, oracle: bool) {
    let GateUpOut { g, u } = out;
    row(
        &blob[(2 * r) * 640..(2 * r + 1) * 640],
        &blob[GU_SCALES + 2 * r * 80..GU_SCALES + (2 * r + 1) * 80],
        aa,
        g,
        oracle,
    );
    row(
        &blob[(2 * r + 1) * 640..(2 * r + 2) * 640],
        &blob[GU_SCALES + (2 * r + 1) * 80..GU_SCALES + (2 * r + 2) * 80],
        aa,
        u,
        oracle,
    );
}
/// Down-projection dot products of row `r` against the activations `aa`.
pub(super) fn down_row(blob: &[u8], r: usize, aa: &[&ActQ], out: &mut [f32], oracle: bool) {
    row(
        &blob[D_CODES + r * 160..D_CODES + (r + 1) * 160],
        &blob[D_SCALES + r * 20..D_SCALES + (r + 1) * 20],
        aa,
        out,
        oracle,
    );
}
