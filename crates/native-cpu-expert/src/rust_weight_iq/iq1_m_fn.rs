//! Moved out of the parent module by STRA-338: fn iq1_m, fn row.

#[allow(unused_imports)]
use super::*;

pub(super) fn iq1_m(g: &Grid, x: &[f32], y: &mut [u8], qw: Option<&[f32]>) -> Result<()> {
    y.fill(0);
    let mut scales = [0.0; 16];
    let mut shifts = [0usize; 16];
    let mut sum = 0.0;
    for &v in x {
        sum += v * v;
    }
    let sigma = 2.0 * sum / 256.0;
    let mut maxs = 0.0;
    for ib in 0..16 {
        let at = ib * 16;
        let xb = &x[at..at + 16];
        let w: [f32; 16] =
            std::array::from_fn(|i| qw.map_or(xb[i] * xb[i], |q| q[at + i] * (sigma + xb[i] * xb[i]).sqrt()));
        let mut max = xb[0].abs();
        for &v in &xb[1..] {
            if v.abs() > max {
                max = v.abs();
            }
        }
        if max < 1e-7 {
            continue;
        }
        let p = pairs::<16>(xb);
        let mut best = -f32::MAX;
        let mut scale = max;
        let (mut b1, mut b2, mut which) = (-1i32, -1i32, -1i32);
        for i1 in 0..=16 {
            for i2 in i1..=16 {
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
        if b1 < 0 || b2 < 0 || which < 0 {
            continue;
        }
        let mut l = [0i8; 16];
        for j in 0..16 {
            l[p[j].index as usize] = if j < (b1 as usize) {
                0
            } else if j < (b2 as usize) {
                1
            } else {
                2
            };
        }
        if scale < 0.0 {
            for q in &mut l {
                *q = 2 - *q;
            }
            scale = -scale;
            which = 3 - which;
        }
        let mut indices = [0usize; 2];
        let mut all = true;
        for k in 0..2 {
            let values = if (k == 0 && which < 2) || (k == 1 && which % 2 == 0) { &XP } else { &XM };
            let at = k * 8;
            let (index, on) = g.resolve_one(&mut l[at..at + 8], &xb[at..at + 8], &w[at..at + 8], scale, values)?;
            indices[k] = index;
            all &= on;
        }
        if !all {
            let (mut qx, mut q2) = (0.0, 0.0);
            for k in 0..2 {
                let values = if (k == 0 && which < 2) || (k == 1 && which % 2 == 0) { &XP } else { &XM };
                let p = &g.points[indices[k]];
                for j in 0..8 {
                    let q = values[((p[j] - 1) / 2) as usize];
                    qx += w[k * 8 + j] * q * xb[k * 8 + j];
                    q2 += w[k * 8 + j] * q * q;
                }
            }
            if qx > 0.0 && q2 > 0.0 {
                scale = qx / q2;
            }
        }
        y[2 * ib] = indices[0] as u8;
        y[2 * ib + 1] = indices[1] as u8;
        y[32 + ib] = (indices[0] >> 8) as u8 | (((indices[1] >> 8) as u8) << 4);
        scales[ib] = scale;
        shifts[ib] = which as usize;
        if scale > maxs {
            maxs = scale;
        }
    }
    if maxs == 0.0 {
        return Ok(());
    }
    let mut d = maxs / 15.0;
    let inv = 1.0 / d;
    let mut sc = [0u16; 4];
    let (mut qx, mut q2) = (0.0, 0.0);
    let masks = [0u8, 128, 8, 136];
    for ib in 0..16 {
        let l = nearest(0.5 * (inv * scales[ib] - 1.0)).clamp(0, 7);
        sc[ib / 4] |= (l as u16) << (3 * (ib % 4));
        y[32 + ib] |= masks[shifts[ib]];
        let at = ib * 16;
        let xb = &x[at..at + 16];
        let w: [f32; 16] =
            std::array::from_fn(|i| qw.map_or(xb[i] * xb[i], |q| q[at + i] * (sigma + xb[i] * xb[i]).sqrt()));
        for k in 0..2 {
            let values = if (k == 0 && shifts[ib] < 2) || (k == 1 && shifts[ib] % 2 == 0) { &XP } else { &XM };
            let index = y[2 * ib + k] as usize | (((y[32 + ib] as usize) << (8 - 4 * k)) & 0x700);
            let p = &g.points[index];
            for j in 0..8 {
                let q = values[((p[j] - 1) / 2) as usize] * (2 * l + 1) as f32;
                qx += w[k * 8 + j] * q * xb[k * 8 + j];
                q2 += w[k * 8 + j] * q * q;
            }
        }
    }
    if q2 > 0.0 {
        d = qx / q2;
    }
    let packed = half_rn(d * 1.1125);
    sc[0] |= (packed & 15) << 12;
    sc[1] |= (packed & 0xf0) << 8;
    sc[2] |= (packed & 0xf00) << 4;
    sc[3] |= packed & 0xf000;
    for (i, v) in sc.into_iter().enumerate() {
        y[48 + i * 2..50 + i * 2].copy_from_slice(&v.to_le_bytes());
    }
    Ok(())
}
pub(in super::super) fn row(kind: Kind, x: &[f32], y: &mut [u8], qw: Option<&[f32]>) -> Result<()> {
    let g = grid(kind)?;
    for (i, (x, y)) in x.chunks_exact(256).zip(y.chunks_exact_mut(kind.block().1)).enumerate() {
        let w = qw.map(|q| &q[i * 256..i * 256 + 256]);
        match kind {
            Kind::Iq2Xxs => iq2_xxs(&g, x, y, w.ok_or(Error::Shape)?)?,
            Kind::Iq2Xs => iq2_xs(&g, x, y, w.ok_or(Error::Shape)?)?,
            Kind::Iq2S => iq2_s(&g, x, y, w)?,
            Kind::Iq3Xxs | Kind::Iq3S => iq3(&g, kind, x, y, w)?,
            Kind::Iq1S => iq1_s(&g, x, y, w.ok_or(Error::Shape)?)?,
            Kind::Iq1M => iq1_m(&g, x, y, w)?,
            _ => return Err(Error::Unsupported),
        }
    }
    Ok(())
}
