//! Moved out of the parent module by STRA-338: fn iq2_xxs, fn iq2_xs.

#[allow(unused_imports)]
use super::*;

pub(super) fn iq2_xxs(g: &Grid, x: &[f32], y: &mut [u8], qw: &[f32]) -> Result<()> {
    let mut scales = [0.0; 8];
    let mut q2 = [0u32; 16];
    y.fill(0);
    put_h(y, 0.0);
    let mut sum = 0.0;
    for &v in x {
        sum += v * v;
    }
    let sigma = sum / 256.0;
    let mut maxs = 0.0;
    for ib in 0..8 {
        let at = ib * 32;
        let xb = &x[at..at + 32];
        let w: [f32; 32] = std::array::from_fn(|i| qw[at + i] * (sigma + xb[i] * xb[i]).sqrt());
        let wa: [f32; 32] = std::array::from_fn(|i| w[i].sqrt());
        let (xv, mut sign) = signs::<32>(xb, &w, true);
        let mut max = xv[0];
        for &v in &xv[1..] {
            if v > max {
                max = v;
            }
        }
        if max < 1e-15 {
            continue;
        }
        let mut l = [0i8; 32];
        let mut lp = [0u8; 32];
        let mut scale = qp(&xv, 4, &mut lp, &w);
        for i in 0..32 {
            l[i] = lp[i] as i8;
        }
        let effective = scale * 3.0;
        if effective <= 0.0 {
            continue;
        }
        let mut best = 0.0;
        for is in -6..=6 {
            let inv = (5.0 + is as f32 * 0.1) / effective;
            let mut aux = [0i8; 32];
            quant_candidates(g, inv, &xv, &wa, 1.0 / inv, &mut aux, 3, &mut [false; 4]);
            let (sx, s2) = totals(&xv, &w, &aux);
            if s2 > 0.0 && sx * sx > best * s2 {
                scale = sx / s2;
                best = scale * sx;
                l = aux;
            }
        }
        if scale > 0.0 {
            quant_candidates(g, 1.0 / scale, &xv, &wa, scale, &mut l, 3, &mut [false; 4]);
            let (sx, s2) = totals(&xv, &w, &l);
            if s2 > 0.0 {
                scale = sx / s2;
            }
        }
        if scale < 0.0 {
            scale = -scale;
            for s in &mut sign {
                *s = !*s & 127;
            }
        }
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
    if maxs == 0.0 {
        return Ok(());
    }
    let d = maxs / 31.0;
    put_h(y, d);
    let inv = 1.0 / d;
    for ib in 0..8 {
        q2[2 * ib + 1] |= (nearest(0.5 * (inv * scales[ib] - 1.0)).clamp(0, 15) as u32) << 28;
    }
    for (i, v) in q2.into_iter().enumerate() {
        y[2 + i * 4..6 + i * 4].copy_from_slice(&v.to_le_bytes());
    }
    Ok(())
}
pub(super) fn iq2_xs(g: &Grid, x: &[f32], y: &mut [u8], qw: &[f32]) -> Result<()> {
    let mut scales = [0.0; 16];
    let mut q2 = [0u16; 32];
    y.fill(0);
    let mut sum = 0.0;
    for &v in x {
        sum += v * v;
    }
    let sigma = sum / 256.0;
    let mut maxs = 0.0;
    for ib in 0..16 {
        let at = ib * 16;
        let xb = &x[at..at + 16];
        let w: [f32; 16] = std::array::from_fn(|i| qw[at + i] * (sigma + xb[i] * xb[i]).sqrt());
        let wa: [f32; 16] = std::array::from_fn(|i| w[i].sqrt());
        let (xv, mut sign) = signs::<16>(xb, &w, true);
        let mut max = xv[0];
        for &v in &xv[1..] {
            if v > max {
                max = v;
            }
        }
        if max < 1e-15 {
            continue;
        }
        let mut l = [0i8; 16];
        let mut on = [true; 2];
        let mut scale = max / 5.0;
        let mut best = 0.0;
        for is in -9..=9 {
            let inv = (5.0 + is as f32 * 0.1) / max;
            let mut aux = [0i8; 16];
            let mut ao = [true; 2];
            quant_candidates(g, inv, &xv, &wa, 1.0 / inv, &mut aux, 3, &mut ao);
            let (sx, s2) = totals(&xv, &w, &aux);
            if s2 > 0.0 && sx * sx > best * s2 {
                scale = sx / s2;
                best = scale * sx;
                l = aux;
                on = ao;
            }
        }
        if on.iter().any(|v| !*v) && scale > 0.0 {
            let inv = 1.0 / scale;
            for k in 0..2 {
                if on[k] {
                    continue;
                }
                let at = k * 8;
                for j in 0..8 {
                    l[at + j] = nearest(0.5 * (inv * xv[at + j] - 1.0)).clamp(0, 2) as i8;
                }
                g.resolve(&mut l[at..at + 8], &xv[at..at + 8], &wa[at..at + 8], scale);
            }
            let (sx, s2) = totals(&xv, &w, &l);
            if s2 > 0.0 {
                scale = sx / s2;
            }
        }
        if scale < 0.0 {
            scale = -scale;
            for s in &mut sign[..2] {
                *s = !*s & 127;
            }
        }
        for k in 0..2 {
            q2[2 * ib + k] = g.index(&l[k * 8..k * 8 + 8])? as u16 | ((sign[k] as u16) << 9);
        }
        scales[ib] = scale;
        if scale > maxs {
            maxs = scale;
        }
    }
    if maxs == 0.0 {
        return Ok(());
    }
    let d = maxs / 31.0;
    put_h(y, d);
    let inv = 1.0 / d;
    for ib in 0..16 {
        let s = nearest(0.5 * (inv * scales[ib] - 1.0)).clamp(0, 15) as u8;
        y[66 + ib / 2] |= s << (4 * (ib % 2));
    }
    for (i, v) in q2.into_iter().enumerate() {
        y[2 + i * 2..4 + i * 2].copy_from_slice(&v.to_le_bytes());
    }
    Ok(())
}
