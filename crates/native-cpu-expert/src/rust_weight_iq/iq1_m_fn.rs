//! Moved out of the parent module by STRA-338: fn iq1_m, fn row.

#[allow(unused_imports)]
use super::*;

/// The level values of group `k` for the delta pattern `which`: bit 1 picks the first group's sign, bit 0 the second's.
fn group_values(k: usize, which: usize) -> &'static [f32; 3] {
    if (k == 0 && which < 2) || (k == 1 && which.is_multiple_of(2)) { &XP } else { &XM }
}
/// The level values element `i` takes in the search under delta pattern `k`.
fn search_values(i: usize, k: usize) -> &'static [f32; 3] {
    if (i < 8 && k < 2) || (i >= 8 && k.is_multiple_of(2)) { &XP } else { &XM }
}
/// `sum(w*x*v)` and `sum(w*v*v)` of the split at `i1`, `i2` for each of the four delta patterns.
fn pattern_moments(w: &[f32; 16], xb: &[f32], p: &[Pair; 16], (i1, i2): (usize, usize)) -> ([f32; 4], [f32; 4]) {
    let mut qx = [0.0; 4];
    let mut q2 = qx;
    for j in 0..16 {
        let i = p[j].index as usize;
        let value = if j < i1 {
            0
        } else if j < i2 {
            1
        } else {
            2
        };
        for k in 0..4 {
            let vals = search_values(i, k);
            qx[k] += w[i] * vals[value] * xb[i];
            q2[k] += w[i] * vals[value] * vals[value];
        }
    }
    (qx, q2)
}
/// The split and delta pattern of the sorted block with the best fit, if any trial had positive weight.
fn best_pattern_split(w: &[f32; 16], xb: &[f32], p: &[Pair; 16]) -> Option<Split> {
    let mut best = -f32::MAX;
    let mut found = None;
    for i1 in 0..=16 {
        for i2 in i1..=16 {
            let (qx, q2) = pattern_moments(w, xb, p, (i1, i2));
            for k in 0..4 {
                if q2[k] > 0.0 && qx[k] * qx[k] > best * q2[k] {
                    let scale = qx[k] / q2[k];
                    best = scale * qx[k];
                    found = Some(Split { scale, b1: i1, b2: i2, tag: k as i8 });
                }
            }
        }
    }
    found
}
/// The grid indices of the two groups of eight, and whether both were on the grid already.
fn resolve_m_groups(
    g: &Grid,
    l: &mut [i8; 16],
    (xb, w): (&[f32], &[f32]),
    (scale, which): (f32, usize),
) -> Result<([usize; 2], bool)> {
    let mut indices = [0usize; 2];
    let mut all = true;
    for (k, slot) in indices.iter_mut().enumerate() {
        let at = k * 8;
        let values = group_values(k, which);
        let (index, on) = g.resolve_one(&mut l[at..at + 8], &xb[at..at + 8], &w[at..at + 8], scale, values)?;
        *slot = index;
        all &= on;
    }
    Ok((indices, all))
}
/// The scale refitted to the resolved grid points, kept when the fit has positive moments.
fn refit_m_scale(g: &Grid, indices: &[usize; 2], (xb, w): (&[f32], &[f32]), (scale, which): (f32, usize)) -> f32 {
    let mut acc = (0.0, 0.0);
    for (k, &index) in indices.iter().enumerate() {
        let at = k * 8;
        let values = group_values(k, which);
        acc = accumulate_group(g, index, (&xb[at..at + 8], &w[at..at + 8]), (values, 1.0), acc);
    }
    if acc.0 > 0.0 && acc.1 > 0.0 { acc.0 / acc.1 } else { scale }
}
/// One fitted IQ1_M sub-block of 16 values: the two grid indices, the scale and the delta pattern.
struct M1Block {
    indices: [usize; 2],
    scale: f32,
    which: usize,
}
fn m1_block(g: &Grid, xb: &[f32], w: &[f32; 16]) -> Result<Option<M1Block>> {
    if max_abs(xb) < 1e-7 {
        return Ok(None);
    }
    let p = pairs::<16>(xb);
    let Some(split) = best_pattern_split(w, xb, &p) else { return Ok(None) };
    let mut l = three_levels(&p, split.b1, split.b2);
    let (mut scale, mut which) = (split.scale, split.tag as usize);
    if scale < 0.0 {
        flip_levels(&mut l);
        scale = -scale;
        which = 3 - which;
    }
    let (indices, all) = resolve_m_groups(g, &mut l, (xb, w), (scale, which))?;
    if !all {
        scale = refit_m_scale(g, &indices, (xb, w), (scale, which));
    }
    Ok(Some(M1Block { indices, scale, which }))
}
/// Writes the index bytes and the ninth-bit nibbles of sub-block `ib`.
fn m1_put_indices(y: &mut [u8], ib: usize, indices: &[usize; 2]) {
    y[2 * ib] = indices[0] as u8;
    y[2 * ib + 1] = indices[1] as u8;
    y[32 + ib] = (indices[0] >> 8) as u8 | (((indices[1] >> 8) as u8) << 4);
}
/// The scale and delta-pattern state of the sub-blocks after the search.
struct M1Scales {
    scales: [f32; 16],
    shifts: [usize; 16],
    maxs: f32,
}
/// Quantizes the sub-block scales to 3 bits (packed four to a word) and ORs each delta pattern into `y[32 + ib]`.
fn write_m1_scale_codes(y: &mut [u8], st: &M1Scales) -> ([u16; 4], [i32; 16]) {
    let inv = 1.0 / (st.maxs / 15.0);
    let masks = [0u8, 128, 8, 136];
    let mut sc = [0u16; 4];
    let mut codes = [0i32; 16];
    for ib in 0..16 {
        let l = nearest(0.5 * (inv * st.scales[ib] - 1.0)).clamp(0, 7);
        sc[ib / 4] |= (l as u16) << (3 * (ib % 4));
        y[32 + ib] |= masks[st.shifts[ib]];
        codes[ib] = l;
    }
    (sc, codes)
}
/// `sum(w*x*q)` and `sum(w*q*q)` of the stored grid points scaled by their sub-block codes, in sub-block order.
fn m1_stored_moments(
    g: &Grid,
    y: &[u8],
    x: &[f32],
    (qw, sigma): (Option<&[f32]>, f32),
    st: &M1Scales,
    codes: &[i32; 16],
) -> (f32, f32) {
    let mut acc = (0.0, 0.0);
    for ib in 0..16 {
        let at = ib * 16;
        let xb = &x[at..at + 16];
        let w: [f32; 16] = block_weights(xb, at, qw, sigma, |i| xb[i] * xb[i]);
        for k in 0..2 {
            let values = group_values(k, st.shifts[ib]);
            let index = y[2 * ib + k] as usize | (((y[32 + ib] as usize) << (8 - 4 * k)) & 0x700);
            let range = k * 8..k * 8 + 8;
            let mult = (2 * codes[ib] + 1) as f32;
            acc = accumulate_group(g, index, (&xb[range.clone()], &w[range]), (values, mult), acc);
        }
    }
    acc
}
/// Writes the half-float super-block scale into the top nibbles of the four scale words, then the words.
fn put_m1_scale_words(y: &mut [u8], mut sc: [u16; 4], d: f32) {
    let packed = half_rn(d * 1.1125);
    sc[0] |= (packed & 15) << 12;
    sc[1] |= (packed & 0xf0) << 8;
    sc[2] |= (packed & 0xf00) << 4;
    sc[3] |= packed & 0xf000;
    for (i, v) in sc.into_iter().enumerate() {
        y[48 + i * 2..50 + i * 2].copy_from_slice(&v.to_le_bytes());
    }
}
fn finish_m1(g: &Grid, y: &mut [u8], x: &[f32], weighting: (Option<&[f32]>, f32), st: &M1Scales) {
    let mut d = st.maxs / 15.0;
    let (sc, codes) = write_m1_scale_codes(y, st);
    let (qx, q2) = m1_stored_moments(g, y, x, weighting, st, &codes);
    if q2 > 0.0 {
        d = qx / q2;
    }
    put_m1_scale_words(y, sc, d);
}
pub(super) fn iq1_m(g: &Grid, x: &[f32], y: &mut [u8], qw: Option<&[f32]>) -> Result<()> {
    y.fill(0);
    let mut st = M1Scales { scales: [0.0; 16], shifts: [0; 16], maxs: 0.0 };
    let sigma = 2.0 * sum_squares(x) / 256.0;
    for ib in 0..16 {
        let at = ib * 16;
        let xb = &x[at..at + 16];
        let w: [f32; 16] = block_weights(xb, at, qw, sigma, |i| xb[i] * xb[i]);
        let Some(b) = m1_block(g, xb, &w)? else { continue };
        m1_put_indices(y, ib, &b.indices);
        st.scales[ib] = b.scale;
        st.shifts[ib] = b.which;
        if b.scale > st.maxs {
            st.maxs = b.scale;
        }
    }
    if st.maxs == 0.0 {
        return Ok(());
    }
    finish_m1(g, y, x, (qw, sigma), &st);
    Ok(())
}
fn row_block(g: &Grid, kind: Kind, x: &[f32], y: &mut [u8], w: Option<&[f32]>) -> Result<()> {
    let required = || w.ok_or(Error::Shape);
    match kind {
        Kind::Iq2Xxs => required().and_then(|w| iq2_xxs(g, x, y, w)),
        Kind::Iq2Xs => required().and_then(|w| iq2_xs(g, x, y, w)),
        Kind::Iq2S => iq2_s(g, x, y, w),
        Kind::Iq3Xxs | Kind::Iq3S => iq3(g, kind, x, y, w),
        Kind::Iq1S => required().and_then(|w| iq1_s(g, x, y, w)),
        Kind::Iq1M => iq1_m(g, x, y, w),
        _ => Err(Error::Unsupported),
    }
}
pub(in super::super) fn row(kind: Kind, x: &[f32], y: &mut [u8], qw: Option<&[f32]>) -> Result<()> {
    let g = grid(kind)?;
    for (i, (x, y)) in x.chunks_exact(256).zip(y.chunks_exact_mut(kind.block().1)).enumerate() {
        let w = qw.map(|q| &q[i * 256..i * 256 + 256]);
        row_block(&g, kind, x, y, w)?;
    }
    Ok(())
}
