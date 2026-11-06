//! Moved out of the parent module by STRA-338: fn qp, fn pack4, fn small, fn e8_half, fn ue4, fn pack_ue4.

#[allow(unused_imports)]
use super::*;

pub(in super::super) fn qp(x: &[f32], nmax: i32, l: &mut [u8], w: &[f32]) -> f32 {
    let mut max = 0.0;
    for &x in x {
        if x > max {
            max = x;
        }
    }
    if max < EPS {
        l.fill(0);
        return 0.0;
    }
    let mut inv = nmax as f32 / max;
    for i in 0..x.len() {
        l[i] = nearest(inv * x[i]) as u8;
    }
    let scale = 1.0 / inv;
    let mut best = 0.0;
    for i in 0..x.len() {
        let d = x[i] - scale * l[i] as f32;
        best += w[i] * d * d;
    }
    for is in -4..=4 {
        if is == 0 {
            continue;
        }
        let ti = (0.1 * is as f32 + nmax as f32) / max;
        let ds = 1.0 / ti;
        let mut err = 0.0;
        for i in 0..x.len() {
            let q = nearest(ti * x[i]).min(nmax);
            let d = x[i] - ds * q as f32;
            err += w[i] * d * d;
        }
        if err < best {
            best = err;
            inv = ti;
        }
    }
    let (mut sx, mut s2) = (0.0, 0.0);
    for i in 0..x.len() {
        let q = nearest(inv * x[i]).min(nmax);
        l[i] = q as u8;
        sx += w[i] * x[i] * q as f32;
        s2 += w[i] * q as f32 * q as f32;
    }
    for _ in 0..5 {
        let mut changed = 0;
        for i in 0..x.len() {
            let mut tx = sx - w[i] * x[i] * l[i] as f32;
            let mut t2 = s2 - w[i] * l[i] as f32 * l[i] as f32;
            if tx > 0.0 && t2 > 0.0 {
                let q = nearest(x[i] * t2 / tx).min(nmax);
                if q != l[i] as i32 {
                    tx += w[i] * x[i] * q as f32;
                    t2 += w[i] * q as f32 * q as f32;
                    if tx * tx * s2 > sx * sx * t2 {
                        l[i] = q as u8;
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
    if s2 > 0.0 { sx / s2 } else { 0.0 }
}
pub(super) fn pack4(l: &[u8], y: &mut [u8]) {
    for j in 0..16 {
        y[j] = l[j] | (l[j + 16] << 4);
    }
}
pub(super) fn small(kind: Kind, x: &[f32], y: &mut [u8], qw: Option<&[f32]>, sigma: f32) {
    if matches!(kind, Kind::F32 | Kind::F16 | Kind::Bf16) {
        match kind {
            Kind::F32 => y.copy_from_slice(&x[0].to_le_bytes()),
            Kind::F16 => put_h(y, 0, x[0]),
            _ => {
                let b = x[0].to_bits();
                let h = if b & 0x7fffffff > 0x7f800000 {
                    (b >> 16) | 64
                } else {
                    b.wrapping_add(0x7fff + ((b >> 16) & 1)) >> 16
                };
                y.copy_from_slice(&(h as u16).to_le_bytes());
            }
        }
        return;
    }
    if kind == Kind::Q1Zero {
        let mut sum = 0.0;
        for &v in x {
            sum += v.abs();
        }
        put_h(y, 0, sum / 128.0);
        y[2..].fill(0);
        for j in 0..128 {
            if x[j] >= 0.0 {
                y[2 + j / 8] |= 1 << (j % 8);
            }
        }
        return;
    }
    if kind == Kind::Q2Zero {
        let (a, _) = max_signed(x);
        put_h(y, 0, a);
        let inv = if a > 0.0 { 1.0 / a } else { 0.0 };
        y[2..].fill(0);
        for j in 0..64 {
            let q = ((x[j] * inv).round() as i32 + 1).clamp(0, 3);
            y[2 + j / 4] |= (q as u8) << (2 * (j % 4));
        }
        return;
    }
    if kind == Kind::Q8Zero {
        let (a, _) = max_signed(x);
        let d = a / 127.0;
        let inv = if d != 0.0 { 1.0 / d } else { 0.0 };
        put_h(y, 0, d);
        for j in 0..32 {
            y[j + 2] = (x[j] * inv).round() as i8 as u8;
        }
        return;
    }
    let is_min = matches!(kind, Kind::Q4One | Kind::Q5One);
    let five = matches!(kind, Kind::Q5Zero | Kind::Q5One);
    let nmax = if five { 31 } else { 15 };
    let mut l = [0u8; 32];
    let (d, m) = if let Some(qw) = qw {
        let w = std::array::from_fn::<_, 32, _>(|j| qw[j] * (sigma + x[j] * x[j]).sqrt());
        if is_min {
            let (s, m) = qkx(x, nmax, &w, &mut l, -0.9, 0.05, 36, false, true);
            (s, -m)
        } else {
            let mut q = [0i8; 32];
            let d = qx(x, if five { 16 } else { 8 }, &mut q, 1, Some(&w));
            for j in 0..32 {
                l[j] = q[j] as u8;
            }
            (d, 0.0)
        }
    } else if is_min {
        let (mut min, mut max) = (f32::MAX, -f32::MAX);
        for &v in x {
            if v < min {
                min = v;
            }
            if v > max {
                max = v;
            }
        }
        let d = (max - min) / nmax as f32;
        let inv = if d != 0.0 { 1.0 / d } else { 0.0 };
        for j in 0..32 {
            let q = ((x[j] - min) * inv + 0.5) as i32;
            l[j] = if five { q as u8 } else { q.min(15) as u8 };
        }
        (d, min)
    } else {
        let (_, max) = max_signed(x);
        let center = if five { 16 } else { 8 };
        let d = max / -(center as f32);
        let inv = if d != 0.0 { 1.0 / d } else { 0.0 };
        for j in 0..32 {
            l[j] = ((x[j] * inv + center as f32 + 0.5) as i8 as i32).min(nmax) as u8;
        }
        (d, 0.0)
    };
    put_h(y, 0, d);
    let head = if is_min {
        put_h(y, 2, m);
        4
    } else {
        2
    };
    if five {
        let mut hi = 0u32;
        for j in 0..16 {
            y[head + 4 + j] = (l[j] & 15) | ((l[j + 16] & 15) << 4);
            hi |= ((l[j] as u32 & 16) >> 4) << j;
            hi |= ((l[j + 16] as u32 & 16) >> 4) << (j + 16);
        }
        y[head..head + 4].copy_from_slice(&hi.to_le_bytes());
    } else {
        pack4(&l, &mut y[head..]);
    }
}
pub(super) fn e8_half(e: u8) -> f32 {
    f32::from_bits(if e < 2 { 0x00200000u32 << e } else { ((e as u32) - 1) << 23 })
}
pub(super) fn ue4(e: u8) -> f32 {
    if e == 0 || e == 127 {
        return 0.0;
    }
    let exp = (e >> 3) & 15;
    let m = e & 7;
    let raw = if exp == 0 {
        m as f32 * f32::from_bits(118 << 23)
    } else {
        (1.0 + m as f32 / 8.0) * f32::from_bits(((exp as i32 - 7 + 127) as u32) << 23)
    };
    raw * 0.5
}
pub(super) fn pack_ue4(mut x: f32) -> u8 {
    if !(x > 0.0) {
        return 0;
    }
    if x > 448.0 {
        x = 448.0;
    }
    let bits = x.to_bits();
    let exp = ((bits >> 23) & 255) as i32 - 127;
    let mut e = exp + 7;
    if e <= 0 {
        let m = (x * 512.0 + 0.5) as i32;
        return if m < 1 { 0 } else { m.min(7) as u8 };
    }
    if e >= 15 {
        return 126;
    }
    let mut m = ((bits >> 20) & 7) + ((bits >> 19) & 1);
    if m > 7 {
        m = 0;
        e += 1;
        if e >= 15 {
            return 126;
        }
    }
    ((e as u32) << 3 | m) as u8
}
