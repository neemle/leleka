//! Moved out of the parent module by STRA-338: impl Grid, fn iq1_s.

#[allow(unused_imports)]
use super::*;

impl Grid {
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
        let at = (-mapped - 1) as usize;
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
pub(super) fn iq1_s(g: &Grid, x: &[f32], y: &mut [u8], qw: &[f32]) -> Result<()> {
    y.fill(0);
    let mut scales = [0.0; 8];
    let mut shifts = [1i8; 8];
    let mut heads = [0u16; 8];
    let mut sum = 0.0;
    for &v in x {
        sum += v * v;
    }
    let sigma = 2.0 * sum / 256.0;
    let mut maxs = 0.0;
    for ib in 0..8 {
        let at = ib * 32;
        let xb = &x[at..at + 32];
        let w: [f32; 32] = std::array::from_fn(|i| qw[at + i] * (sigma + xb[i] * xb[i]).sqrt());
        let mut max = xb[0].abs();
        for &v in &xb[1..] {
            if v.abs() > max {
                max = v.abs();
            }
        }
        if max < 1e-12 {
            continue;
        }
        let p = pairs::<32>(xb);
        let mut sx = [0.0; 33];
        let mut sw = sx;
        for j in 0..32 {
            let i = p[j].index as usize;
            sx[j + 1] = sx[j] + w[i] * xb[i];
            sw[j + 1] = sw[j] + w[i];
        }
        let mut best = -f32::MAX;
        let mut scale = max;
        let (mut b1, mut b2, mut shift) = (-1i32, -1i32, 0i8);
        for i1 in 0..=32 {
            for i2 in i1..=32 {
                for (values, s) in [(&XP, 1i8), (&XM, -1i8)] {
                    let qx =
                        (sx[i1] - sx[0]) * values[0] + (sx[i2] - sx[i1]) * values[1] + (sx[32] - sx[i2]) * values[2];
                    let q2 = (sw[i1] - sw[0]) * values[0] * values[0]
                        + (sw[i2] - sw[i1]) * values[1] * values[1]
                        + (sw[32] - sw[i2]) * values[2] * values[2];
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
        if b1 < 0 || b2 < 0 || shift == 0 {
            continue;
        }
        let mut l = [0i8; 32];
        for j in 0..32 {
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
            shift = -shift;
        }
        let values = if shift == 1 { &XP } else { &XM };
        let mut indices = [0usize; 4];
        let mut all = true;
        for k in 0..4 {
            let at = k * 8;
            let (index, on) = g.resolve_one(&mut l[at..at + 8], &xb[at..at + 8], &w[at..at + 8], scale, values)?;
            indices[k] = index;
            all &= on;
        }
        if !all {
            let (mut qx, mut q2) = (0.0, 0.0);
            for k in 0..4 {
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
        let mut high = 0u16;
        for k in 0..4 {
            y[2 + ib * 4 + k] = indices[k] as u8;
            high |= ((indices[k] >> 8) as u16) << (3 * k);
        }
        heads[ib] = high;
        scales[ib] = scale;
        shifts[ib] = shift;
        if scale > maxs {
            maxs = scale;
        }
    }
    if maxs == 0.0 {
        return Ok(());
    }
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
    Ok(())
}
