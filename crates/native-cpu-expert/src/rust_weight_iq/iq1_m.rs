//! IQ1_M quantizer: per 16-value block split search and scale refit over the shift patterns, packed super-block
//! scales, and row(), the per-kind 256-value block dispatch for the IQ1/IQ2/IQ3 quantizers.

use super::alloc::{sum_sq, weights};
use super::grid::{abs_max, flip_levels, split_levels};
use super::{
    Error, Grid, Kind, Pair, Result, XM, XP, grid, half_rn, iq1_s, iq2_s, iq2_xs, iq2_xxs, iq3, nearest, pairs,
};

/// What the IQ1_M search settled on for one block of 16.
struct Iq1MFit {
    scale: f32,
    which: usize,
    indices: [usize; 2],
}
pub(super) fn iq1_m(g: &Grid, x: &[f32], y: &mut [u8], qw: Option<&[f32]>) -> Result<()> {
    y.fill(0);
    let mut scales = [0.0; 16];
    let mut shifts = [0usize; 16];
    let sigma = 2.0 * sum_sq(x) / 256.0;
    let mut maxs = 0.0;
    for ib in 0..16 {
        let at = ib * 16;
        let xb = &x[at..at + 16];
        let w: [f32; 16] = weights(xb, qw.map(|q| &q[at..at + 16]), sigma, |v| v * v);
        let Some(fit) = iq1_m_block(g, xb, &w)? else { continue };
        y[2 * ib] = fit.indices[0] as u8;
        y[2 * ib + 1] = fit.indices[1] as u8;
        y[32 + ib] = (fit.indices[0] >> 8) as u8 | (((fit.indices[1] >> 8) as u8) << 4);
        scales[ib] = fit.scale;
        shifts[ib] = fit.which;
        if fit.scale > maxs {
            maxs = fit.scale;
        }
    }
    if maxs == 0.0 {
        return Ok(());
    }
    iq1_m_scales(g, (x, y), (qw, sigma), (&scales, &shifts), maxs);
    Ok(())
}
/// The values (+ or - shifted grid) of half `k` of a block of 16 for the shift pattern `which`.
fn half_values(k: usize, which: usize) -> &'static [f32; 3] {
    if (k == 0 && which < 2) || (k == 1 && which % 2 == 0) { &XP } else { &XM }
}
/// The fit of one block of 16; None for a block the search leaves empty.
fn iq1_m_block(g: &Grid, xb: &[f32], w: &[f32; 16]) -> Result<Option<Iq1MFit>> {
    let max = abs_max(xb);
    if max < 1e-7 {
        return Ok(None);
    }
    let p = pairs::<16>(xb);
    let Some((mut scale, mut which, b1, b2)) = iq1_m_search(&p, (xb, w), max) else { return Ok(None) };
    let mut l = split_levels(&p, b1, b2);
    if scale < 0.0 {
        flip_levels(&mut l);
        scale = -scale;
        which = 3 - which;
    }
    let mut indices = [0usize; 2];
    let mut all = true;
    for k in 0..2 {
        let at = k * 8;
        let xw = (&xb[at..at + 8], &w[at..at + 8]);
        let (index, on) = g.resolve_one(&mut l[at..at + 8], xw, scale, half_values(k, which))?;
        indices[k] = index;
        all &= on;
    }
    if !all {
        scale = iq1_m_refit(g, &indices, (xb, w), (which, scale));
    }
    Ok(Some(Iq1MFit { scale, which, indices }))
}
/// The split points and shift pattern with the best fit as (scale, which, b1, b2); None when no split fits.
fn iq1_m_search(p: &[Pair; 16], xw: (&[f32], &[f32; 16]), max: f32) -> Option<(f32, usize, usize, usize)> {
    let mut best = -f32::MAX;
    let mut scale = max;
    let (mut b1, mut b2, mut which) = (-1i32, -1i32, -1i32);
    for i1 in 0..=16 {
        for i2 in i1..=16 {
            let (qx, q2) = iq1_m_sums(p, xw, (i1, i2));
            for k in 0..4 {
                if q2[k] > 0.0 && qx[k] * qx[k] > best * q2[k] {
                    scale = qx[k] / q2[k];
                    best = scale * qx[k];
                    b1 = i1 as i32;
                    b2 = i2 as i32;
                    which = k as i32;
                }
            }
        }
    }
    if b1 < 0 || b2 < 0 || which < 0 { None } else { Some((scale, which as usize, b1 as usize, b2 as usize)) }
}
/// The weighted sums (sum w*q*x, sum w*q*q) of the four shift patterns for the split `(i1, i2)`.
fn iq1_m_sums(p: &[Pair; 16], xw: (&[f32], &[f32; 16]), split: (usize, usize)) -> ([f32; 4], [f32; 4]) {
    let (xb, w) = xw;
    let (i1, i2) = split;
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
            let vals = if (i < 8 && k < 2) || (i >= 8 && k % 2 == 0) { &XP } else { &XM };
            qx[k] += w[i] * vals[value] * xb[i];
            q2[k] += w[i] * vals[value] * vals[value];
        }
    }
    (qx, q2)
}
/// The scale refit against the chosen grid points; unchanged unless both sums are positive.
/// `shape` is (which, scale).
fn iq1_m_refit(g: &Grid, indices: &[usize; 2], xw: (&[f32], &[f32; 16]), shape: (usize, f32)) -> f32 {
    let (xb, w) = xw;
    let (which, scale) = shape;
    let (mut qx, mut q2) = (0.0, 0.0);
    for k in 0..2 {
        let values = half_values(k, which);
        let p = &g.points[indices[k]];
        for j in 0..8 {
            let q = values[((p[j] - 1) / 2) as usize];
            qx += w[k * 8 + j] * q * xb[k * 8 + j];
            q2 += w[k * 8 + j] * q * q;
        }
    }
    if qx > 0.0 && q2 > 0.0 { qx / q2 } else { scale }
}
/// Block-scale levels and shift flags into y, and the super-block scale refit against the stored indices.
/// `xy` is (x, y), `im` is (imatrix, sigma) and `blocks` is (scales, shifts).
fn iq1_m_scales(
    g: &Grid,
    xy: (&[f32], &mut [u8]),
    im: (Option<&[f32]>, f32),
    blocks: (&[f32; 16], &[usize; 16]),
    maxs: f32,
) {
    let (x, y) = xy;
    let (qw, sigma) = im;
    let (scales, shifts) = blocks;
    let mut d = maxs / 15.0;
    let inv = 1.0 / d;
    let mut sc = [0u16; 4];
    let mut acc = (0.0, 0.0);
    let masks = [0u8, 128, 8, 136];
    for ib in 0..16 {
        let l = nearest(0.5 * (inv * scales[ib] - 1.0)).clamp(0, 7);
        sc[ib / 4] |= (l as u16) << (3 * (ib % 4));
        y[32 + ib] |= masks[shifts[ib]];
        let at = ib * 16;
        let xb = &x[at..at + 16];
        let w: [f32; 16] = weights(xb, qw.map(|q| &q[at..at + 16]), sigma, |v| v * v);
        iq1_m_accumulate(g, y, (ib, shifts[ib], l), (xb, &w), &mut acc);
    }
    if acc.1 > 0.0 {
        d = acc.0 / acc.1;
    }
    iq1_m_store_scales(y, sc, d);
}
/// Spreads the half-precision super-block scale over the top nibbles of the four scale words and stores them.
fn iq1_m_store_scales(y: &mut [u8], mut sc: [u16; 4], d: f32) {
    let packed = half_rn(d * 1.1125);
    sc[0] |= (packed & 15) << 12;
    sc[1] |= (packed & 0xf0) << 8;
    sc[2] |= (packed & 0xf00) << 4;
    sc[3] |= packed & 0xf000;
    for (i, v) in sc.into_iter().enumerate() {
        y[48 + i * 2..50 + i * 2].copy_from_slice(&v.to_le_bytes());
    }
}
/// Adds block `ib`'s (sum w*q*x, sum w*q*q) at the stored grid indices and block scale level to `acc`;
/// `block` is (ib, shift pattern, scale level).
fn iq1_m_accumulate(g: &Grid, y: &[u8], block: (usize, usize, i32), xw: (&[f32], &[f32; 16]), acc: &mut (f32, f32)) {
    let (ib, shift, l) = block;
    let (xb, w) = xw;
    for k in 0..2 {
        let values = half_values(k, shift);
        let index = y[2 * ib + k] as usize | (((y[32 + ib] as usize) << (8 - 4 * k)) & 0x700);
        let p = &g.points[index];
        for j in 0..8 {
            let q = values[((p[j] - 1) / 2) as usize] * (2 * l + 1) as f32;
            acc.0 += w[k * 8 + j] * q * xb[k * 8 + j];
            acc.1 += w[k * 8 + j] * q * q;
        }
    }
}
pub(in super::super) fn row(kind: Kind, x: &[f32], y: &mut [u8], qw: Option<&[f32]>) -> Result<()> {
    let g = grid(kind)?;
    for (i, (x, y)) in x.chunks_exact(256).zip(y.chunks_exact_mut(kind.block().1)).enumerate() {
        let w = qw.map(|q| &q[i * 256..i * 256 + 256]);
        row_block(kind, &g, (x, y), w)?;
    }
    Ok(())
}
/// Quantizes one 256-value block with the quantizer of `kind`.
fn row_block(kind: Kind, g: &Grid, xy: (&[f32], &mut [u8]), w: Option<&[f32]>) -> Result<()> {
    let (x, y) = xy;
    match kind {
        Kind::Iq2Xxs => iq2_xxs(g, x, y, w.ok_or(Error::Shape)?),
        Kind::Iq2Xs => iq2_xs(g, x, y, w.ok_or(Error::Shape)?),
        Kind::Iq2S => iq2_s(g, x, y, w),
        Kind::Iq3Xxs | Kind::Iq3S => iq3(g, kind, x, y, w),
        Kind::Iq1S => iq1_s(g, x, y, w.ok_or(Error::Shape)?),
        Kind::Iq1M => iq1_m(g, x, y, w),
        _ => Err(Error::Unsupported),
    }
}
