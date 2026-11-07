//! Moved out of the parent module by STRA-338: fn iq2_xxs, fn iq2_xs.

#[allow(unused_imports)]
use super::*;

/// One fitted IQ2_XXS sub-block of 32 values: levels, sign bytes and scale.
struct Xxs {
    l: [i8; 32],
    sign: [u8; 4],
    scale: f32,
}
/// Scale of the best of the 13 trials around `effective`, with the levels it produced.
fn xxs_search(g: &Grid, b: &Folded<32>, effective: f32, first: ([i8; 32], f32)) -> ([i8; 32], f32) {
    let (mut l, mut scale) = first;
    let mut best = 0.0;
    for is in -6..=6 {
        let inv = (5.0 + is as f32 * 0.1) / effective;
        let mut aux = [0i8; 32];
        quant_candidates(g, inv, b.xv, b.wa, 1.0 / inv, &mut aux, 3, &mut [false; 4]);
        let (sx, s2) = totals(b.xv, b.w, &aux);
        if s2 > 0.0 && sx * sx > best * s2 {
            scale = sx / s2;
            best = scale * sx;
            l = aux;
        }
    }
    (l, scale)
}
/// Re-rounds all levels against the fitted scale and refits the scale to them.
fn xxs_refit(g: &Grid, b: &Folded<32>, l: &mut [i8; 32], scale: f32) -> f32 {
    quant_candidates(g, 1.0 / scale, b.xv, b.wa, scale, l, 3, &mut [false; 4]);
    let (sx, s2) = totals(b.xv, b.w, l);
    if s2 > 0.0 { sx / s2 } else { scale }
}
fn xxs_block(g: &Grid, xb: &[f32], at: usize, qw: &[f32], sigma: f32) -> Option<Xxs> {
    let w: [f32; 32] = block_weights(xb, at, Some(qw), sigma, |_| 0.0);
    let wa = square_roots(&w);
    let (xv, mut sign) = signs::<32>(xb, &w, true);
    if max_value(&xv) < 1e-15 {
        return None;
    }
    let mut lp = [0u8; 32];
    let mut scale = qp(&xv, 4, &mut lp, &w);
    let mut l: [i8; 32] = std::array::from_fn(|i| lp[i] as i8);
    let effective = scale * 3.0;
    if effective <= 0.0 {
        return None;
    }
    let b = Folded { xv: &xv, w: &w, wa: &wa };
    (l, scale) = xxs_search(g, &b, effective, (l, scale));
    if scale > 0.0 {
        scale = xxs_refit(g, &b, &mut l, scale);
    }
    if scale < 0.0 {
        scale = -scale;
        negate_signs(&mut sign, 127);
    }
    Some(Xxs { l, sign, scale })
}
/// Packs the four grid indices and sign groups of sub-block `ib` into the 32-bit words `q2`.
fn xxs_store(g: &Grid, q2: &mut [u32; 16], ib: usize, b: &Xxs) -> Result<()> {
    for k in 0..4 {
        let i = g.index(&b.l[k * 8..k * 8 + 8])?;
        q2[2 * ib] |= (i as u32) << (8 * k);
        q2[2 * ib + 1] |= (b.sign[k] as u32) << (7 * k);
    }
    Ok(())
}
/// Adds the 4-bit sub-block scale codes and writes the packed words.
fn xxs_finish(y: &mut [u8], q2: &mut [u32; 16], scales: &[f32; 8], maxs: f32) {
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
pub(super) fn iq2_xxs(g: &Grid, x: &[f32], y: &mut [u8], qw: &[f32]) -> Result<()> {
    let mut scales = [0.0; 8];
    let mut q2 = [0u32; 16];
    y.fill(0);
    put_h(y, 0.0);
    let sigma = sum_squares(x) / 256.0;
    let mut maxs = 0.0;
    for (ib, scale) in scales.iter_mut().enumerate() {
        let at = ib * 32;
        let Some(b) = xxs_block(g, &x[at..at + 32], at, qw, sigma) else { continue };
        xxs_store(g, &mut q2, ib, &b)?;
        *scale = b.scale;
        if b.scale > maxs {
            maxs = b.scale;
        }
    }
    if maxs == 0.0 {
        return Ok(());
    }
    xxs_finish(y, &mut q2, &scales, maxs);
    Ok(())
}
/// One fitted IQ2_XS sub-block of 16 values: levels, sign bytes and scale.
struct Xs {
    l: [i8; 16],
    sign: [u8; 4],
    scale: f32,
}
fn xs_block(g: &Grid, xb: &[f32], at: usize, qw: &[f32], sigma: f32) -> Option<Xs> {
    let w: [f32; 16] = block_weights(xb, at, Some(qw), sigma, |_| 0.0);
    let wa = square_roots(&w);
    let (xv, mut sign) = signs::<16>(xb, &w, true);
    let max = max_value(&xv);
    if max < 1e-15 {
        return None;
    }
    let b = Folded { xv: &xv, w: &w, wa: &wa };
    let mut fit = search_scale(g, &b, max, &Plan { center: 5.0, step: 0.1, tries: 9, top: 3 }, [true; 2]);
    refit_off_grid(g, &b, &mut fit, 3, false);
    if fit.scale < 0.0 {
        fit.scale = -fit.scale;
        negate_signs(&mut sign[..2], 127);
    }
    Some(Xs { l: fit.l, sign, scale: fit.scale })
}
/// Packs the two grid indices and 7-bit signs of sub-block `ib` into the 16-bit words `q2`.
fn xs_store(g: &Grid, q2: &mut [u16; 32], ib: usize, b: &Xs) -> Result<()> {
    for k in 0..2 {
        q2[2 * ib + k] = g.index(&b.l[k * 8..k * 8 + 8])? as u16 | ((b.sign[k] as u16) << 9);
    }
    Ok(())
}
/// Writes the 4-bit sub-block scale codes and the packed words.
fn xs_finish(y: &mut [u8], q2: &[u16; 32], scales: &[f32; 16], maxs: f32) {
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
pub(super) fn iq2_xs(g: &Grid, x: &[f32], y: &mut [u8], qw: &[f32]) -> Result<()> {
    let mut scales = [0.0; 16];
    let mut q2 = [0u16; 32];
    y.fill(0);
    let sigma = sum_squares(x) / 256.0;
    let mut maxs = 0.0;
    for (ib, scale) in scales.iter_mut().enumerate() {
        let at = ib * 16;
        let Some(b) = xs_block(g, &x[at..at + 16], at, qw, sigma) else { continue };
        xs_store(g, &mut q2, ib, &b)?;
        *scale = b.scale;
        if b.scale > maxs {
            maxs = b.scale;
        }
    }
    if maxs == 0.0 {
        return Ok(());
    }
    xs_finish(y, &q2, &scales, maxs);
    Ok(())
}
