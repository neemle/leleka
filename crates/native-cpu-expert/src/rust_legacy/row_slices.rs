//! Row slicing of the planar Q2 blob: where the codes and scales of one gate, up or down row live.

#[allow(unused_imports)]
use super::*;

/// The activation leaves of `acts` in the first slots of an eight-slot array whose other slots point at `empty`.
pub(super) fn activation_refs<'a>(
    acts: impl Iterator<Item = &'a PlanarActivation>,
    empty: &'a ActQ,
) -> [&'a ActQ; MAX_ROWS] {
    let mut refs = [empty; MAX_ROWS];
    for (t, act) in acts.enumerate() {
        refs[t] = &act.0;
    }
    refs
}
/// Write `v[t]` as cell `r` of output `t`, for the first `v.len()` outputs.
pub(super) fn store_cells(out: &mut [&mut [f32]], r: usize, v: &[f32]) {
    for (cells, x) in out.iter_mut().zip(v) {
        cells[r] = *x;
    }
}
/// Write `silu(g[t]) * u[t]` as cell `r` of output `t`, for the first `g.len()` outputs.
pub(super) fn store_silu_cells(out: &mut [&mut [f32]], r: usize, g: &[f32], u: &[f32]) {
    for ((cells, g), u) in out.iter_mut().zip(g).zip(u) {
        cells[r] = silu(*g, *u);
    }
}
/// Gate row `r` (the even row of the interleaved gate/up pair) against `a`, written to `out`.
pub(super) fn gate_row(blob: &[u8], r: usize, a: &[&ActQ], out: &mut [f32], oracle: bool) {
    let codes = &blob[(2 * r) * 640..(2 * r + 1) * 640];
    let scales = &blob[GU_SCALES + 2 * r * 80..GU_SCALES + (2 * r + 1) * 80];
    row(codes, scales, a, out, oracle);
}
/// Up row `r` (the odd row of the interleaved gate/up pair) against `a`, written to `out`.
pub(super) fn up_row(blob: &[u8], r: usize, a: &[&ActQ], out: &mut [f32], oracle: bool) {
    let codes = &blob[(2 * r + 1) * 640..(2 * r + 2) * 640];
    let scales = &blob[GU_SCALES + (2 * r + 1) * 80..GU_SCALES + (2 * r + 2) * 80];
    row(codes, scales, a, out, oracle);
}
/// Down row `r` against `a`, written to `out`.
pub(super) fn down_row(blob: &[u8], r: usize, a: &[&ActQ], out: &mut [f32], oracle: bool) {
    let codes = &blob[D_CODES + r * 160..D_CODES + (r + 1) * 160];
    let scales = &blob[D_SCALES + r * 20..D_SCALES + (r + 1) * 20];
    row(codes, scales, a, out, oracle);
}
