//! IQ1_S block quantizer (split search over sorted values, scale refit, packed scales and group heads) with the
//! Grid point resolution (resolve_one, best_neighbor) and the level helpers it shares with IQ1_M.

use super::alloc::{sum_sq, weights};
use super::{Error, Grid, Pair, Result, XM, XP, nearest, pairs, put_h};

impl Grid {
    pub(super) fn resolve_one(
        &self,
        l: &mut [i8],
        xw: (&[f32], &[f32]),
        scale: f32,
        v: &[f32; 3],
    ) -> Result<(usize, bool)> {
        let mapped = self.map[self.key(l)];
        if mapped >= 0 {
            return Ok((mapped as usize, true));
        }
        let index = self.best_neighbor((-mapped - 1) as usize, |p| point_error(p, v, scale, xw));
        // Finite inputs can still overflow this weighted error calculation. Pinned
        // GGML's no-finite-best fallback indexes beyond its local point array.
        // Refuse that arithmetic domain rather than reproducing an invalid access.
        if index == usize::MAX {
            return Err(Error::NonFinite);
        }
        for i in 0..8 {
            l[i] = (self.points[index][i] - 1) / 2;
        }
        Ok((index, false))
    }
    /// The neighbor table entry at `at`: the point with the smallest `err`, the first one winning ties
    /// (usize::MAX when no error is below f32::MAX).
    fn best_neighbor(&self, at: usize, err: impl Fn(&[i8; 8]) -> f32) -> usize {
        let mut best = f32::MAX;
        let mut index = usize::MAX;
        for &g in &self.neighbors[at + 1..at + 1 + self.neighbors[at] as usize] {
            let e = err(&self.points[g as usize]);
            if e < best {
                best = e;
                index = g as usize;
            }
        }
        index
    }
}
/// Weighted squared error of the grid point `p`, scaled by `scale` through the values `v`, against `xw` = (x, w).
fn point_error(p: &[i8; 8], v: &[f32; 3], scale: f32, xw: (&[f32], &[f32])) -> f32 {
    let (x, w) = xw;
    let mut err = 0.0;
    for i in 0..8 {
        let q = v[((p[i] - 1) / 2) as usize];
        let d = scale * q - x[i];
        err += w[i] * d * d;
    }
    err
}
/// Largest magnitude of a block.
pub(super) fn abs_max(xb: &[f32]) -> f32 {
    let mut max = xb[0].abs();
    for &v in &xb[1..] {
        if v.abs() > max {
            max = v.abs();
        }
    }
    max
}
/// Level 0 for the first `b1` sorted values, 1 up to `b2`, 2 for the rest; indexed by original position.
pub(super) fn split_levels<const N: usize>(p: &[Pair; N], b1: usize, b2: usize) -> [i8; N] {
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
/// Mirrors the levels for a negative scale.
pub(super) fn flip_levels(l: &mut [i8]) {
    for q in l {
        *q = 2 - *q;
    }
}
/// What the IQ1_S search settled on for one block of 32.
struct Iq1Fit {
    scale: f32,
    shift: i8,
    indices: [usize; 4],
}
pub(super) fn iq1_s(g: &Grid, x: &[f32], y: &mut [u8], qw: &[f32]) -> Result<()> {
    y.fill(0);
    let mut scales = [0.0; 8];
    let mut shifts = [1i8; 8];
    let mut heads = [0u16; 8];
    let sigma = 2.0 * sum_sq(x) / 256.0;
    let mut maxs = 0.0;
    for ib in 0..8 {
        let at = ib * 32;
        let xb = &x[at..at + 32];
        let w: [f32; 32] = weights(xb, Some(&qw[at..at + 32]), sigma, |v| v * v);
        let Some(fit) = iq1_s_block(g, xb, &w)? else { continue };
        let mut high = 0u16;
        for k in 0..4 {
            y[2 + ib * 4 + k] = fit.indices[k] as u8;
            high |= ((fit.indices[k] >> 8) as u16) << (3 * k);
        }
        heads[ib] = high;
        scales[ib] = fit.scale;
        shifts[ib] = fit.shift;
        if fit.scale > maxs {
            maxs = fit.scale;
        }
    }
    if maxs == 0.0 {
        return Ok(());
    }
    iq1_s_scales(y, maxs, &scales, &shifts, &mut heads);
    Ok(())
}
/// The fit of one block of 32; None for a block the search leaves empty.
fn iq1_s_block(g: &Grid, xb: &[f32], w: &[f32; 32]) -> Result<Option<Iq1Fit>> {
    let max = abs_max(xb);
    if max < 1e-12 {
        return Ok(None);
    }
    let p = pairs::<32>(xb);
    let Some((mut scale, mut shift, b1, b2)) = iq1_s_search(&iq1_prefix(&p, xb, w), max) else { return Ok(None) };
    let mut l = split_levels(&p, b1, b2);
    if scale < 0.0 {
        flip_levels(&mut l);
        scale = -scale;
        shift = -shift;
    }
    let values = if shift == 1 { &XP } else { &XM };
    let (indices, all) = iq1_s_resolve(g, &mut l, (xb, w), scale, values)?;
    if !all {
        scale = iq1_s_refit(g, &indices, (xb, w), values, scale);
    }
    Ok(Some(Iq1Fit { scale, shift, indices }))
}
/// Prefix sums of w*x and w over the values in sorted order (index 0 is the empty prefix).
fn iq1_prefix(p: &[Pair; 32], xb: &[f32], w: &[f32; 32]) -> ([f32; 33], [f32; 33]) {
    let mut sx = [0.0; 33];
    let mut sw = sx;
    for j in 0..32 {
        let i = p[j].index as usize;
        sx[j + 1] = sx[j] + w[i] * xb[i];
        sw[j + 1] = sw[j] + w[i];
    }
    (sx, sw)
}
/// The split points and sign with the best fit as (scale, shift, b1, b2); None when no split fits.
fn iq1_s_search(prefix: &([f32; 33], [f32; 33]), max: f32) -> Option<(f32, i8, usize, usize)> {
    let mut best = -f32::MAX;
    let mut scale = max;
    let (mut b1, mut b2, mut shift) = (-1i32, -1i32, 0i8);
    for i1 in 0..=32 {
        for i2 in i1..=32 {
            for (values, s) in [(&XP, 1i8), (&XM, -1i8)] {
                let (qx, q2) = iq1_s_sums(prefix, (i1, i2), values);
                if q2 > 0.0 && qx * qx > best * q2 {
                    scale = qx / q2;
                    best = scale * qx;
                    b1 = i1 as i32;
                    b2 = i2 as i32;
                    shift = s;
                }
            }
        }
    }
    if b1 < 0 || b2 < 0 || shift == 0 { None } else { Some((scale, shift, b1 as usize, b2 as usize)) }
}
fn iq1_s_sums(prefix: &([f32; 33], [f32; 33]), split: (usize, usize), values: &[f32; 3]) -> (f32, f32) {
    let (sx, sw) = prefix;
    let (i1, i2) = split;
    let qx = (sx[i1] - sx[0]) * values[0] + (sx[i2] - sx[i1]) * values[1] + (sx[32] - sx[i2]) * values[2];
    let q2 = (sw[i1] - sw[0]) * values[0] * values[0]
        + (sw[i2] - sw[i1]) * values[1] * values[1]
        + (sw[32] - sw[i2]) * values[2] * values[2];
    (qx, q2)
}
/// Grid indices of the four groups of 8 and whether all of them sat on the grid; `xw` is (x, w).
fn iq1_s_resolve(
    g: &Grid,
    l: &mut [i8; 32],
    xw: (&[f32], &[f32; 32]),
    scale: f32,
    values: &[f32; 3],
) -> Result<([usize; 4], bool)> {
    let mut indices = [0usize; 4];
    let mut all = true;
    for k in 0..4 {
        let at = k * 8;
        let (index, on) = g.resolve_one(&mut l[at..at + 8], (&xw.0[at..at + 8], &xw.1[at..at + 8]), scale, values)?;
        indices[k] = index;
        all &= on;
    }
    Ok((indices, all))
}
/// The scale refit against the chosen grid points; unchanged unless both sums are positive. `xw` is (x, w).
fn iq1_s_refit(g: &Grid, indices: &[usize; 4], xw: (&[f32], &[f32; 32]), values: &[f32; 3], scale: f32) -> f32 {
    let (xb, w) = xw;
    let (mut qx, mut q2) = (0.0, 0.0);
    for k in 0..4 {
        let p = &g.points[indices[k]];
        for j in 0..8 {
            let q = values[((p[j] - 1) / 2) as usize];
            qx += w[k * 8 + j] * q * xb[k * 8 + j];
            q2 += w[k * 8 + j] * q * q;
        }
    }
    if qx > 0.0 && q2 > 0.0 { qx / q2 } else { scale }
}
/// The block-scale levels and shift flags (with the 3-bit group heads) and the super-block scale.
fn iq1_s_scales(y: &mut [u8], maxs: f32, scales: &[f32; 8], shifts: &[i8; 8], heads: &mut [u16; 8]) {
    let d = maxs / 15.0;
    put_h(y, d * 1.125);
    let inv = 1.0 / d;
    for ib in 0..8 {
        let mut l = nearest(0.5 * (inv * scales[ib] - 1.0)).clamp(0, 7) as u16;
        if shifts[ib] == -1 {
            l |= 8;
        }
        heads[ib] |= l << 12;
        y[34 + ib * 2..36 + ib * 2].copy_from_slice(&heads[ib].to_le_bytes());
    }
}
