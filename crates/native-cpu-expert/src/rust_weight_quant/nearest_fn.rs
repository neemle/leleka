//! Moved out of the parent module by STRA-338: fn nearest, fn put_h, fn h, fn max_signed, fn weight, fn qx ....

#[allow(unused_imports)]
use super::*;

pub(in super::super) fn nearest(x: f32) -> i32 {
    debug_assert!(x.abs() <= 4194303.0);
    let bits = (x + 12582912.0).to_bits();
    (bits & 0x7fffff) as i32 - 0x400000
}
pub(super) fn put_h(y: &mut [u8], at: usize, x: f32) {
    y[at..at + 2].copy_from_slice(&half_rn(x).to_le_bytes());
}
pub(super) fn h(y: &[u8], at: usize) -> f32 {
    half(u16::from_le_bytes([y[at], y[at + 1]]))
}
pub(super) fn max_signed(x: &[f32]) -> (f32, f32) {
    let (mut a, mut v) = (0.0, 0.0);
    for &f in x {
        if f.abs() > a {
            a = f.abs();
            v = f;
        }
    }
    (a, v)
}
pub(super) fn weight(x: f32, rmse: i32, qw: Option<f32>) -> f32 {
    qw.unwrap_or_else(|| match rmse {
        1 => x * x,
        2 => 1.0,
        3 => x.abs(),
        _ => x.abs().sqrt(),
    })
}
pub(in super::super) fn qx(x: &[f32], nmax: i32, l: &mut [i8], mut rmse: i32, qw: Option<&[f32]>) -> f32 {
    let (amax, max) = max_signed(x);
    if amax < EPS {
        l.fill(0);
        return 0.0;
    }
    let mut inv = -(nmax as f32) / max;
    if rmse == 0 {
        for (&x, l) in x.iter().zip(l) {
            *l = (nmax + nearest(inv * x).clamp(-nmax, nmax - 1)) as i8;
        }
        return 1.0 / inv;
    }
    let early = rmse < 0;
    if early {
        rmse = -rmse;
    }
    let (mut sx, mut s2) = (0.0, 0.0);
    for i in 0..x.len() {
        let q = nearest(inv * x[i]).clamp(-nmax, nmax - 1);
        l[i] = (q + nmax) as i8;
        let w = weight(x[i], rmse, qw.map(|w| w[i]));
        sx += w * x[i] * q as f32;
        s2 += w * q as f32 * q as f32;
    }
    let mut scale = if s2 != 0.0 { sx / s2 } else { 0.0 };
    if early {
        return if s2 > 0.0 { 0.5 * (scale + 1.0 / inv) } else { 1.0 / inv };
    }
    let mut best = scale * sx;
    for is in -9..=9 {
        if is == 0 {
            continue;
        }
        inv = -(nmax as f32 + 0.1 * is as f32) / max;
        sx = 0.0;
        s2 = 0.0;
        for i in 0..x.len() {
            let q = nearest(inv * x[i]).clamp(-nmax, nmax - 1);
            let w = weight(x[i], rmse, qw.map(|w| w[i]));
            sx += w * x[i] * q as f32;
            s2 += w * q as f32 * q as f32;
        }
        if s2 > 0.0 && sx * sx > best * s2 {
            for i in 0..x.len() {
                l[i] = (nmax + nearest(inv * x[i]).clamp(-nmax, nmax - 1)) as i8;
            }
            scale = sx / s2;
            best = scale * sx;
        }
    }
    scale
}
pub(super) fn q3(x: &[f32], l: &mut [i8]) -> f32 {
    let (a, max) = max_signed(x);
    if a < EPS {
        l.fill(0);
        return 0.0;
    }
    let inv = -4.0 / max;
    let (mut sx, mut s2) = (0.0, 0.0);
    for i in 0..x.len() {
        let q = nearest(inv * x[i]).clamp(-4, 3);
        l[i] = q as i8;
        let w = x[i] * x[i];
        sx += w * x[i] * q as f32;
        s2 += w * q as f32 * q as f32;
    }
    for _ in 0..5 {
        let mut changed = 0;
        for i in 0..x.len() {
            let w = x[i] * x[i];
            let mut tx = sx - w * x[i] * l[i] as f32;
            if tx > 0.0 {
                let mut t2 = s2 - w * l[i] as f32 * l[i] as f32;
                let q = nearest(x[i] * t2 / tx).clamp(-4, 3);
                if q != l[i] as i32 {
                    tx += w * x[i] * q as f32;
                    t2 += w * q as f32 * q as f32;
                    if t2 > 0.0 && tx * tx * s2 > sx * sx * t2 {
                        l[i] = q as i8;
                        sx = tx;
                        s2 = t2;
                        changed += 1;
                    }
                }
            }
        }
        if changed == 0 {
            break;
        }
    }
    for l in l {
        *l += 4;
    }
    if s2 > 0.0 { sx / s2 } else { 0.0 }
}
/// qkx2/qkx3 have the same search tree; qkx3 differs in max<=min and implicit x^2 weights.
pub(super) fn qkx(
    x: &[f32],
    nmax: i32,
    w: &[f32],
    l: &mut [u8],
    rmin: f32,
    rdelta: f32,
    nstep: i32,
    mad: bool,
    third: bool,
) -> (f32, f32) {
    let (mut min, mut max) = (x[0], x[0]);
    let (mut sw, mut sx) = (w[0], w[0] * x[0]);
    for i in 1..x.len() {
        if x[i] < min {
            min = x[i];
        }
        if x[i] > max {
            max = x[i];
        }
        sw += w[i];
        sx += w[i] * x[i];
    }
    if min > 0.0 {
        min = 0.0;
    }
    if (third && max <= min) || (!third && max == min) {
        l.fill(0);
        return (0.0, -min);
    }
    let mut inv = nmax as f32 / (max - min);
    let mut scale = 1.0 / inv;
    let mut best = 0.0;
    for i in 0..x.len() {
        l[i] = nearest(inv * (x[i] - min)).clamp(0, nmax) as u8;
        let diff = scale * l[i] as f32 + min - x[i];
        best += w[i] * if mad { diff.abs() } else { diff * diff };
    }
    let mut aux = [0u8; 32];
    for is in 0..=nstep {
        inv = (rmin + rdelta * is as f32 + nmax as f32) / (max - min);
        let (mut sl, mut sl2, mut sxl) = (0.0, 0.0, 0.0);
        for i in 0..x.len() {
            let q = nearest(inv * (x[i] - min)).clamp(0, nmax);
            aux[i] = q as u8;
            sl += w[i] * q as f32;
            sl2 += w[i] * q as f32 * q as f32;
            sxl += w[i] * q as f32 * x[i];
        }
        let det = sw * sl2 - sl * sl;
        if det > 0.0 {
            let mut ds = (sw * sxl - sx * sl) / det;
            let mut dm = (sl2 * sx - sl * sxl) / det;
            if dm > 0.0 {
                dm = 0.0;
                ds = sxl / sl2;
            }
            let mut error = 0.0;
            for i in 0..x.len() {
                let diff = ds * aux[i] as f32 + dm - x[i];
                error += w[i] * if mad { diff.abs() } else { diff * diff };
            }
            if error < best {
                l.copy_from_slice(&aux[..x.len()]);
                best = error;
                scale = ds;
                min = dm;
            }
        }
    }
    (scale, -min)
}
