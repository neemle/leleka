//! IQ2_XXS and IQ2_XS quantizers: per-block scale search over candidate scales with sign bytes, then packing of
//! the scale levels and grid indices into the super-block.

use super::alloc::{Block, Trial, fix_groups, flip, search_scale, sum_sq, vmax, weights};
use super::{CandidateStep, Grid, QuantTarget, Result, nearest, put_h, qp, quant_candidates, totals};

pub(super) fn iq2_xxs(g: &Grid, x: &[f32], y: &mut [u8], qw: &[f32]) -> Result<()> {
    let mut scales = [0.0; 8];
    let mut q2 = [0u32; 16];
    y.fill(0);
    put_h(y, 0.0);
    let sigma = sum_sq(x) / 256.0;
    let mut maxs = 0.0;
    for ib in 0..8 {
        let at = ib * 32;
        let Some((scale, l, sign)) = iq2_xxs_block(g, &x[at..at + 32], &qw[at..at + 32], sigma) else { continue };
        for k in 0..4 {
            let i = g.index(&l[k * 8..k * 8 + 8])?;
            q2[2 * ib] |= (i as u32) << (8 * k);
            q2[2 * ib + 1] |= (sign[k] as u32) << (7 * k);
        }
        scales[ib] = scale;
        if scale > maxs {
            maxs = scale;
        }
    }
    if maxs != 0.0 {
        iq2_xxs_finish(y, &mut q2, &scales, maxs);
    }
    Ok(())
}
/// Writes the super-block scale, merges the block scale levels into the packed words and stores them.
fn iq2_xxs_finish(y: &mut [u8], q2: &mut [u32; 16], scales: &[f32; 8], maxs: f32) {
    let d = maxs / 31.0;
    put_h(y, d);
    let inv = 1.0 / d;
    for ib in 0..8 {
        q2[2 * ib + 1] |= (nearest(0.5 * (inv * scales[ib] - 1.0)).clamp(0, 15) as u32) << 28;
    }
    for (i, v) in q2.iter().enumerate() {
        y[2 + i * 4..6 + i * 4].copy_from_slice(&v.to_le_bytes());
    }
}
/// (scale, levels, sign bytes) of one block of 32; None for a block that stays empty.
fn iq2_xxs_block(g: &Grid, xb: &[f32], qb: &[f32], sigma: f32) -> Option<(f32, [i8; 32], [u8; 4])> {
    let b = Block::<32>::new(xb, weights(xb, Some(qb), sigma, |v| v * v), true);
    if vmax(&b.xv) < 1e-15 {
        return None;
    }
    let mut lp = [0u8; 32];
    let scale = qp(&b.xv, 4, &mut lp, &b.w);
    let effective = scale * 3.0;
    if effective <= 0.0 {
        return None;
    }
    let (mut scale, l) = iq2_xxs_search(g, &b, (scale, lp.map(|v| v as i8)), effective);
    let mut sign = b.sign;
    if scale < 0.0 {
        scale = -scale;
        flip(&mut sign, 127);
    }
    Some((scale, l, sign))
}
/// Tries the 13 scales around `effective`, keeps the best levels, then re-quantizes them at the final scale;
/// `start` is the initial (scale, levels).
fn iq2_xxs_search(g: &Grid, b: &Block<32>, start: (f32, [i8; 32]), effective: f32) -> (f32, [i8; 32]) {
    let (mut scale, mut l) = start;
    let mut best = 0.0;
    for is in -6..=6 {
        let inv = (5.0 + is as f32 * 0.1) / effective;
        let mut aux = [0i8; 32];
        let step = CandidateStep { inv, scale: 1.0 / inv, max: 3 };
        quant_candidates(g, QuantTarget { x: &b.xv, w: &b.wa }, step, &mut aux, &mut [false; 4]);
        let (sx, s2) = totals(&b.xv, &b.w, &aux);
        if s2 > 0.0 && sx * sx > best * s2 {
            scale = sx / s2;
            best = scale * sx;
            l = aux;
        }
    }
    if scale > 0.0 {
        let step = CandidateStep { inv: 1.0 / scale, scale, max: 3 };
        quant_candidates(g, QuantTarget { x: &b.xv, w: &b.wa }, step, &mut l, &mut [false; 4]);
        let (sx, s2) = totals(&b.xv, &b.w, &l);
        if s2 > 0.0 {
            scale = sx / s2;
        }
    }
    (scale, l)
}
pub(super) fn iq2_xs(g: &Grid, x: &[f32], y: &mut [u8], qw: &[f32]) -> Result<()> {
    let mut scales = [0.0; 16];
    let mut q2 = [0u16; 32];
    y.fill(0);
    let sigma = sum_sq(x) / 256.0;
    let mut maxs = 0.0;
    for ib in 0..16 {
        let at = ib * 16;
        let Some((scale, l, sign)) = iq2_xs_block(g, &x[at..at + 16], &qw[at..at + 16], sigma) else { continue };
        for k in 0..2 {
            q2[2 * ib + k] = g.index(&l[k * 8..k * 8 + 8])? as u16 | ((sign[k] as u16) << 9);
        }
        scales[ib] = scale;
        if scale > maxs {
            maxs = scale;
        }
    }
    if maxs != 0.0 {
        iq2_xs_finish(y, &q2, &scales, maxs);
    }
    Ok(())
}
/// Writes the super-block scale, the block scale levels and the packed words.
fn iq2_xs_finish(y: &mut [u8], q2: &[u16; 32], scales: &[f32; 16], maxs: f32) {
    let d = maxs / 31.0;
    put_h(y, d);
    let inv = 1.0 / d;
    for ib in 0..16 {
        let s = nearest(0.5 * (inv * scales[ib] - 1.0)).clamp(0, 15) as u8;
        y[66 + ib / 2] |= s << (4 * (ib % 2));
    }
    for (i, v) in q2.iter().enumerate() {
        y[2 + i * 2..4 + i * 2].copy_from_slice(&v.to_le_bytes());
    }
}
/// (scale, levels, sign bytes) of one block of 16; None for a block that stays empty.
fn iq2_xs_block(g: &Grid, xb: &[f32], qb: &[f32], sigma: f32) -> Option<(f32, [i8; 16], [u8; 4])> {
    let b = Block::<16>::new(xb, weights(xb, Some(qb), sigma, |v| v * v), true);
    let max = vmax(&b.xv);
    if max < 1e-15 {
        return None;
    }
    let trial = Trial { centre: 5.0, step: 0.1, tries: 9, levels: 3 };
    let mut fit = search_scale::<16, 2>(g, &b, max, trial, [true; 2]);
    fix_groups(g, &b, &mut fit, true, 3);
    let mut sign = b.sign;
    if fit.scale < 0.0 {
        fit.scale = -fit.scale;
        flip(&mut sign[..2], 127);
    }
    Some((fit.scale, fit.l, sign))
}
