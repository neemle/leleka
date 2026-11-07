//! Reductions and small helpers shared by the IQ block quantizers.

#[allow(unused_imports)]
use super::*;

/// Largest magnitude of a block.
pub(super) fn max_abs(xb: &[f32]) -> f32 {
    let mut max = xb[0].abs();
    for &v in &xb[1..] {
        if v.abs() > max {
            max = v.abs();
        }
    }
    max
}
/// Largest value of a block of magnitudes.
pub(super) fn max_value(xv: &[f32]) -> f32 {
    let mut max = xv[0];
    for &v in &xv[1..] {
        if v > max {
            max = v;
        }
    }
    max
}
/// Importance weights of the block at `at`: the imatrix scaled by the block energy, or `plain(i)` without one.
pub(super) fn block_weights<const N: usize>(
    xb: &[f32],
    at: usize,
    qw: Option<&[f32]>,
    sigma: f32,
    plain: impl Fn(usize) -> f32,
) -> [f32; N] {
    std::array::from_fn(|i| qw.map_or(plain(i), |q| q[at + i] * (sigma + xb[i] * xb[i]).sqrt()))
}
pub(super) fn square_roots<const N: usize>(w: &[f32; N]) -> [f32; N] {
    std::array::from_fn(|i| w[i].sqrt())
}
/// Complements the sign bytes within `mask` (127 for seven-bit signs, 255 for whole bytes).
pub(super) fn negate_signs(signs: &mut [u8], mask: u8) {
    for s in signs {
        *s = !*s & mask;
    }
}
