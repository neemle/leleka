//! The three-level split of a sorted block and the grid resolution shared by the IQ1_S and IQ1_M blocks.

#[allow(unused_imports)]
use super::*;

/// The best split of a sorted block into three level runs: both cut positions, the scale and a variant tag
/// (the shift sign of IQ1_S, the delta pattern of IQ1_M).
pub(super) struct Split {
    pub(super) scale: f32,
    pub(super) b1: usize,
    pub(super) b2: usize,
    pub(super) tag: i8,
}
/// Levels 0, 1, 2 for the sorted positions before `b1`, before `b2` and after; `p` maps positions to elements.
pub(super) fn three_levels<const N: usize>(p: &[Pair; N], b1: usize, b2: usize) -> [i8; N] {
    let mut l = [0i8; N];
    for j in 0..N {
        l[p[j].index as usize] = if j < b1 {
            0
        } else if j < b2 {
            1
        } else {
            2
        };
    }
    l
}
/// Mirrors the three levels (0 <-> 2) after a negative scale was made positive.
pub(super) fn flip_levels(l: &mut [i8]) {
    for q in l {
        *q = 2 - *q;
    }
}
/// Adds the weighted moments of the grid point `index` read through `values` (and scaled by `mult`) to `acc`.
pub(super) fn accumulate_group(
    g: &Grid,
    index: usize,
    (x8, w8): (&[f32], &[f32]),
    (values, mult): (&[f32; 3], f32),
    acc: (f32, f32),
) -> (f32, f32) {
    let (mut qx, mut q2) = acc;
    let p = &g.points[index];
    for j in 0..8 {
        let q = values[((p[j] - 1) / 2) as usize] * mult;
        qx += w8[j] * q * x8[j];
        q2 += w8[j] * q * q;
    }
    (qx, q2)
}
