//! Moved out of the parent module by STRA-338: fn iq3, fn iq2_s, fn compare_pair, fn pairs.

#[allow(unused_imports)]
use super::*;

pub(super) fn iq3(g: &Grid, kind: Kind, x: &[f32], y: &mut [u8], qw: Option<&[f32]>) -> Result<()> {
    let full = kind == Kind::Iq3S;
    let mut scales = [0.0; 8];
    let mut flags = [0u32; 8];
    let mut q3 = [0u8; 104];
    y.fill(0);
    let mut sum = 0.0;
    for &v in x {
        sum += v * v;
    }
    let sigma = 2.0 * sum / 256.0;
    let mut maxs = 0.0;
    for ib in 0..8 {
        let at = ib * 32;
        let xb = &x[at..at + 32];
        let w: [f32; 32] =
            std::array::from_fn(|i| qw.map_or(xb[i] * xb[i], |q| q[at + i] * (sigma + xb[i] * xb[i]).sqrt()));
        let wa: [f32; 32] = std::array::from_fn(|i| w[i].sqrt());
        let (xv, mut sign) = signs::<32>(xb, &w, !full);
        let mut max = xv[0];
        for &v in &xv[1..] {
            if v > max {
                max = v;
            }
        }
        if (full && max == 0.0) || (!full && max < 1e-8) {
            continue;
        }
        let mut l = [0i8; 32];
        let mut on = [!full; 8];
        let mut scale = max / 15.0;
        let mut best = 0.0;
        let tries = if full { 9 } else { 15 };
        for is in -tries..=tries {
            let inv = (15.0 + is as f32 * 0.2) / max;
            let mut aux = [0i8; 32];
            let mut ao = [true; 8];
            quant_candidates(g, inv, &xv, &wa, 1.0 / inv, &mut aux, 8, &mut ao);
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
            for k in 0..8 {
                if !full && on[k] {
                    continue;
                }
                let at = k * 4;
                for j in 0..4 {
                    l[at + j] = nearest(0.5 * (inv * xv[at + j] - 1.0)).clamp(0, 7) as i8;
                }
                g.resolve(&mut l[at..at + 4], &xv[at..at + 4], &wa[at..at + 4], scale);
            }
            let (sx, s2) = totals(&xv, &w, &l);
            if s2 > 0.0 {
                scale = sx / s2;
            }
        }
        if scale < 0.0 {
            scale = -scale;
            for s in &mut sign {
                *s = if full { !*s } else { !*s & 127 };
            }
        }
        for k in 0..8 {
            let index = g.index(&l[k * 4..k * 4 + 4])?;
            q3[ib * 8 + k] = index as u8;
            if full {
                y[66 + ib] |= ((index >> 8) as u8) << k;
            }
        }
        if full {
            y[74 + ib * 4..78 + ib * 4].copy_from_slice(&sign);
        } else {
            flags[ib] = sign[0] as u32 | ((sign[1] as u32) << 7) | ((sign[2] as u32) << 14) | ((sign[3] as u32) << 21);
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
    put_h(y, d * if full { 1.033 } else { 1.0125 });
    let inv = 1.0 / d;
    for ib in 0..8 {
        let s = nearest(0.5 * (inv * scales[ib] - 1.0)).clamp(0, 15) as u8;
        if full {
            y[106 + ib / 2] |= s << (4 * (ib % 2));
        } else {
            flags[ib] |= (s as u32) << 28;
        }
    }
    y[2..66].copy_from_slice(&q3[..64]);
    if !full {
        for (i, v) in flags.into_iter().enumerate() {
            y[66 + i * 4..70 + i * 4].copy_from_slice(&v.to_le_bytes());
        }
    }
    Ok(())
}
pub(super) fn iq2_s(g: &Grid, x: &[f32], y: &mut [u8], qw: Option<&[f32]>) -> Result<()> {
    let mut scales = [0.0; 16];
    y.fill(0);
    let mut sum = 0.0;
    for &v in x {
        sum += v * v;
    }
    let sigma = 2.0 * sum / 256.0;
    let mut maxs = 0.0;
    for ib in 0..16 {
        let at = ib * 16;
        let xb = &x[at..at + 16];
        let w: [f32; 16] = std::array::from_fn(|i| {
            qw.map_or(0.25 * sigma + xb[i] * xb[i], |q| q[at + i] * (sigma + xb[i] * xb[i]).sqrt())
        });
        let wa: [f32; 16] = std::array::from_fn(|i| w[i].sqrt());
        let (xv, mut sign) = signs::<16>(xb, &w, false);
        let mut max = xv[0];
        for &v in &xv[1..] {
            if v > max {
                max = v;
            }
        }
        if max < 1e-8 {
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
                *s = !*s;
            }
        }
        for k in 0..2 {
            let index = g.index(&l[k * 8..k * 8 + 8])?;
            let i8 = 2 * ib + k;
            y[2 + i8] = index as u8;
            y[66 + i8 / 4] |= ((index >> 8) as u8) << (2 * (i8 % 4));
            y[34 + i8] = sign[k];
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
    put_h(y, d * 0.9875);
    let inv = 1.0 / d;
    for ib in 0..16 {
        let s = nearest(0.5 * (inv * scales[ib] - 1.0)).clamp(0, 15) as u8;
        y[74 + ib / 2] |= s << (4 * (ib % 2));
    }
    Ok(())
}
pub(super) unsafe extern "C" fn compare_pair(a: *const std::ffi::c_void, b: *const std::ffi::c_void) -> i32 {
    unsafe {
        let a = (*a.cast::<Pair>()).value;
        let b = (*b.cast::<Pair>()).value;
        if a < b {
            -1
        } else if a > b {
            1
        } else {
            0
        }
    }
}
pub(super) fn pairs<const N: usize>(x: &[f32]) -> [Pair; N] {
    let mut p = std::array::from_fn(|j| Pair { value: x[j], index: j as i32 }); /* SAFETY: `p` is N initialized repr(C) Pair values and compare_pair reads exactly two of them; qsort retains nothing. NaN keys make the comparator inconsistent and can only mis-order the (<= 256 B) array. */
    unsafe {
        qsort(p.as_mut_ptr().cast(), N, std::mem::size_of::<Pair>(), compare_pair);
    }
    p
}
