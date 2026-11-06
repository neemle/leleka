//! Moved out of the parent module by STRA-338: impl Grid, fn iq1_s.

#[allow(unused_imports)]
use super::*;

impl Grid {
    /// The neighbour of the off-grid slot `at` with the smallest weighted error when read through `values`.
    fn best_valued_neighbor(&self, at: usize, scale: f32, (x, w): (&[f32], &[f32]), values: &[f32; 3]) -> usize {
        let mut best = f32::MAX;
        let mut index = usize::MAX;
        for &g in &self.neighbors[at + 1..at + 1 + self.neighbors[at] as usize] {
            let p = &self.points[g as usize];
            let mut err = 0.0;
            for i in 0..8 {
                let q = values[((p[i] - 1) / 2) as usize];
                let d = scale * q - x[i];
                err += w[i] * d * d;
            }
            if err < best {
                best = err;
                index = g as usize;
            }
        }
        index
    }
    pub(super) fn resolve_one(
        &self,
        l: &mut [i8],
        x: &[f32],
        w: &[f32],
        scale: f32,
        values: &[f32; 3],
    ) -> Result<(usize, bool)> {
        let mapped = self.map[self.key(l)];
        if mapped >= 0 {
            return Ok((mapped as usize, true));
        }
        let index = self.best_valued_neighbor((-mapped - 1) as usize, scale, (x, w), values);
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
}
/// Prefix sums of `w*x` and of `w` along the sorted order `p`.
fn prefix_sums(w: &[f32; 32], xb: &[f32], p: &[Pair; 32]) -> ([f32; 33], [f32; 33]) {
    let mut sx = [0.0; 33];
    let mut sw = sx;
    for j in 0..32 {
        let i = p[j].index as usize;
        sx[j + 1] = sx[j] + w[i] * xb[i];
        sw[j + 1] = sw[j] + w[i];
    }
    (sx, sw)
}
/// `sum(w*x*v)` and `sum(w*v*v)` of the split at `i1`, `i2` when the three runs take the levels `values`.
fn split_moments(sx: &[f32; 33], sw: &[f32; 33], (i1, i2): (usize, usize), values: &[f32; 3]) -> (f32, f32) {
    let qx = (sx[i1] - sx[0]) * values[0] + (sx[i2] - sx[i1]) * values[1] + (sx[32] - sx[i2]) * values[2];
    let q2 = (sw[i1] - sw[0]) * values[0] * values[0]
        + (sw[i2] - sw[i1]) * values[1] * values[1]
        + (sw[32] - sw[i2]) * values[2] * values[2];
    (qx, q2)
}
/// The split of the sorted block with the best fit over both shift variants, if any trial had positive weight.
fn best_split(sx: &[f32; 33], sw: &[f32; 33]) -> Option<Split> {
    let mut best = -f32::MAX;
    let mut found = None;
    for i1 in 0..=32 {
        for i2 in i1..=32 {
            for (values, tag) in [(&XP, 1i8), (&XM, -1i8)] {
                let (qx, q2) = split_moments(sx, sw, (i1, i2), values);
                if q2 > 0.0 && qx * qx > best * q2 {
                    let scale = qx / q2;
                    best = scale * qx;
                    found = Some(Split { scale, b1: i1, b2: i2, tag });
                }
            }
        }
    }
    found
}
/// The grid indices of the four groups of eight, and whether all of them were on the grid already.
fn resolve_s_groups(
    g: &Grid,
    l: &mut [i8; 32],
    (xb, w): (&[f32], &[f32]),
    scale: f32,
    values: &[f32; 3],
) -> Result<([usize; 4], bool)> {
    let mut indices = [0usize; 4];
    let mut all = true;
    for (k, slot) in indices.iter_mut().enumerate() {
        let at = k * 8;
        let (index, on) = g.resolve_one(&mut l[at..at + 8], &xb[at..at + 8], &w[at..at + 8], scale, values)?;
        *slot = index;
        all &= on;
    }
    Ok((indices, all))
}
/// The scale refitted to the resolved grid points, kept when the fit has positive moments.
fn refit_s_scale(g: &Grid, indices: &[usize; 4], (xb, w): (&[f32], &[f32]), values: &[f32; 3], scale: f32) -> f32 {
    let mut acc = (0.0, 0.0);
    for (k, &index) in indices.iter().enumerate() {
        let at = k * 8;
        acc = accumulate_group(g, index, (&xb[at..at + 8], &w[at..at + 8]), (values, 1.0), acc);
    }
    if acc.0 > 0.0 && acc.1 > 0.0 { acc.0 / acc.1 } else { scale }
}
/// One fitted IQ1_S sub-block of 32 values: the four grid indices, the scale and the shift sign.
struct S1Block {
    indices: [usize; 4],
    scale: f32,
    shift: i8,
}
fn s1_block(g: &Grid, xb: &[f32], w: &[f32; 32]) -> Result<Option<S1Block>> {
    if max_abs(xb) < 1e-12 {
        return Ok(None);
    }
    let p = pairs::<32>(xb);
    let (sx, sw) = prefix_sums(w, xb, &p);
    let Some(split) = best_split(&sx, &sw) else { return Ok(None) };
    let mut l = three_levels(&p, split.b1, split.b2);
    let (mut scale, mut shift) = (split.scale, split.tag);
    if scale < 0.0 {
        flip_levels(&mut l);
        scale = -scale;
        shift = -shift;
    }
    let values = if shift == 1 { &XP } else { &XM };
    let (indices, all) = resolve_s_groups(g, &mut l, (xb, w), scale, values)?;
    if !all {
        scale = refit_s_scale(g, &indices, (xb, w), values, scale);
    }
    Ok(Some(S1Block { indices, scale, shift }))
}
/// Writes the index bytes of sub-block `ib` and returns its word of ninth index bits.
fn s1_put_indices(y: &mut [u8], ib: usize, indices: &[usize; 4]) -> u16 {
    let mut high = 0u16;
    for k in 0..4 {
        y[2 + ib * 4 + k] = indices[k] as u8;
        high |= ((indices[k] >> 8) as u16) << (3 * k);
    }
    high
}
/// Writes the super-block scale and the per-sub-block scale codes with their shift bit.
fn s1_finish(y: &mut [u8], heads: &mut [u16; 8], (scales, shifts): (&[f32; 8], &[i8; 8]), maxs: f32) {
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
pub(super) fn iq1_s(g: &Grid, x: &[f32], y: &mut [u8], qw: &[f32]) -> Result<()> {
    y.fill(0);
    let mut scales = [0.0; 8];
    let mut shifts = [1i8; 8];
    let mut heads = [0u16; 8];
    let sigma = 2.0 * sum_squares(x) / 256.0;
    let mut maxs = 0.0;
    for ib in 0..8 {
        let at = ib * 32;
        let xb = &x[at..at + 32];
        let w: [f32; 32] = block_weights(xb, at, Some(qw), sigma, |_| 0.0);
        let Some(b) = s1_block(g, xb, &w)? else { continue };
        heads[ib] = s1_put_indices(y, ib, &b.indices);
        scales[ib] = b.scale;
        shifts[ib] = b.shift;
        if b.scale > maxs {
            maxs = b.scale;
        }
    }
    if maxs == 0.0 {
        return Ok(());
    }
    s1_finish(y, &mut heads, (&scales, &shifts), maxs);
    Ok(())
}
