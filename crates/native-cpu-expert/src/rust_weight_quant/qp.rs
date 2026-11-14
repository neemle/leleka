//! Weighted scale search (qp) and the small-block formats of 32 or fewer values per block (F32/F16/BF16, Q1, Q2, Q4/Q5
//! with and without minimum, Q8), plus the e8/ue4 scale helpers and nibble packing they use.

use super::nearest::Qkx;
use super::{EPS, Kind, max_signed, nearest, put_h, qkx, qx};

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
    let inv = qp_scale(x, nmax, l, w, max);
    qp_refine(x, nmax, l, w, inv)
}
/// The inverse scale among nmax/max and the eight 0.1-steps around it with the smallest weighted error;
/// `l` holds the levels of nmax/max on return.
fn qp_scale(x: &[f32], nmax: i32, l: &mut [u8], w: &[f32], max: f32) -> f32 {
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
    for is in (-4..=4).filter(|&is| is != 0) {
        let ti = (0.1 * is as f32 + nmax as f32) / max;
        let err = qp_error(x, nmax, w, ti);
        if err < best {
            best = err;
            inv = ti;
        }
    }
    inv
}
/// Weighted squared error of the levels at the inverse scale `ti`.
fn qp_error(x: &[f32], nmax: i32, w: &[f32], ti: f32) -> f32 {
    let ds = 1.0 / ti;
    let mut err = 0.0;
    for i in 0..x.len() {
        let q = nearest(ti * x[i]).min(nmax);
        let d = x[i] - ds * q as f32;
        err += w[i] * d * d;
    }
    err
}
/// Levels at `inv`, then up to five sweeps moving single levels while the fit improves; the scale.
fn qp_refine(x: &[f32], nmax: i32, l: &mut [u8], w: &[f32], inv: f32) -> f32 {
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
            if let Some((q, tx, t2)) = qp_move(x[i], w[i], l[i], nmax, (sx, s2)) {
                l[i] = q;
                sx = tx;
                s2 = t2;
                changed += 1;
            }
        }
        if changed == 0 {
            break;
        }
    }
    if s2 > 0.0 { sx / s2 } else { 0.0 }
}
/// The new level and sums when changing the level `li` of `xi` (weight `wi`) improves the fit; `sums` is (sx, s2).
fn qp_move(xi: f32, wi: f32, li: u8, nmax: i32, sums: (f32, f32)) -> Option<(u8, f32, f32)> {
    let (sx, s2) = sums;
    let mut tx = sx - wi * xi * li as f32;
    let mut t2 = s2 - wi * li as f32 * li as f32;
    if !(tx > 0.0 && t2 > 0.0) {
        return None;
    }
    let q = nearest(xi * t2 / tx).min(nmax);
    if q == li as i32 {
        return None;
    }
    tx += wi * xi * q as f32;
    t2 += wi * q as f32 * q as f32;
    if tx * tx * s2 > sx * sx * t2 { Some((q as u8, tx, t2)) } else { None }
}
pub(super) fn pack4(l: &[u8], y: &mut [u8]) {
    for j in 0..16 {
        y[j] = l[j] | (l[j + 16] << 4);
    }
}
pub(super) fn small(kind: Kind, x: &[f32], y: &mut [u8], qw: Option<&[f32]>, sigma: f32) {
    match kind {
        Kind::F32 | Kind::F16 | Kind::Bf16 => small_float(kind, x, y),
        Kind::Q1Zero => small_q1(x, y),
        Kind::Q2Zero => small_q2(x, y),
        Kind::Q8Zero => small_q8(x, y),
        _ => small_q45(kind, x, y, qw, sigma),
    }
}
fn small_float(kind: Kind, x: &[f32], y: &mut [u8]) {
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
}
fn small_q1(x: &[f32], y: &mut [u8]) {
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
}
fn small_q2(x: &[f32], y: &mut [u8]) {
    let (a, _) = max_signed(x);
    put_h(y, 0, a);
    let inv = if a > 0.0 { 1.0 / a } else { 0.0 };
    y[2..].fill(0);
    for j in 0..64 {
        let q = ((x[j] * inv).round() as i32 + 1).clamp(0, 3);
        y[2 + j / 4] |= (q as u8) << (2 * (j % 4));
    }
}
fn small_q8(x: &[f32], y: &mut [u8]) {
    let (a, _) = max_signed(x);
    let d = a / 127.0;
    let inv = if d != 0.0 { 1.0 / d } else { 0.0 };
    put_h(y, 0, d);
    for j in 0..32 {
        y[j + 2] = (x[j] * inv).round() as i8 as u8;
    }
}
/// What distinguishes Q4_0/Q4_1/Q5_0/Q5_1: a minimum is stored, five bits, and the top level.
#[derive(Clone, Copy)]
struct Shape {
    is_min: bool,
    five: bool,
    nmax: i32,
}
fn small_q45(kind: Kind, x: &[f32], y: &mut [u8], qw: Option<&[f32]>, sigma: f32) {
    let five = matches!(kind, Kind::Q5Zero | Kind::Q5One);
    let shape = Shape { is_min: matches!(kind, Kind::Q4One | Kind::Q5One), five, nmax: if five { 31 } else { 15 } };
    let mut l = [0u8; 32];
    let (d, m) = match qw {
        Some(qw) => small_weighted(x, qw, sigma, shape, &mut l),
        None if shape.is_min => small_plain_min(x, shape, &mut l),
        None => small_plain_sym(x, shape, &mut l),
    };
    put_h(y, 0, d);
    let head = if shape.is_min {
        put_h(y, 2, m);
        4
    } else {
        2
    };
    if five {
        pack5(&l, y, head);
    } else {
        pack4(&l, &mut y[head..]);
    }
}
/// Levels from the importance-weighted search; (scale, minimum).
fn small_weighted(x: &[f32], qw: &[f32], sigma: f32, shape: Shape, l: &mut [u8; 32]) -> (f32, f32) {
    let w = std::array::from_fn::<_, 32, _>(|j| qw[j] * (sigma + x[j] * x[j]).sqrt());
    if shape.is_min {
        let (s, m) = qkx(x, shape.nmax, &w, l, Qkx::WEIGHTED);
        return (s, -m);
    }
    let mut q = [0i8; 32];
    let d = qx(x, if shape.five { 16 } else { 8 }, &mut q, 1, Some(&w));
    for j in 0..32 {
        l[j] = q[j] as u8;
    }
    (d, 0.0)
}
/// Reference levels of Q4_1/Q5_1 from the min and max of the block; (scale, minimum).
fn small_plain_min(x: &[f32], shape: Shape, l: &mut [u8; 32]) -> (f32, f32) {
    let (mut min, mut max) = (f32::MAX, -f32::MAX);
    for &v in x {
        if v < min {
            min = v;
        }
        if v > max {
            max = v;
        }
    }
    let d = (max - min) / shape.nmax as f32;
    let inv = if d != 0.0 { 1.0 / d } else { 0.0 };
    for j in 0..32 {
        let q = ((x[j] - min) * inv + 0.5) as i32;
        l[j] = if shape.five { q as u8 } else { q.min(15) as u8 };
    }
    (d, min)
}
/// Reference levels of Q4_0/Q5_0 around the centre level; (scale, 0).
fn small_plain_sym(x: &[f32], shape: Shape, l: &mut [u8; 32]) -> (f32, f32) {
    let (_, max) = max_signed(x);
    let center = if shape.five { 16 } else { 8 };
    let d = max / -(center as f32);
    let inv = if d != 0.0 { 1.0 / d } else { 0.0 };
    for j in 0..32 {
        l[j] = ((x[j] * inv + center as f32 + 0.5) as i8 as i32).min(shape.nmax) as u8;
    }
    (d, 0.0)
}
/// Five-bit packing: the low nibbles at `head + 4`, the fifth bits as a little-endian u32 at `head`.
fn pack5(l: &[u8; 32], y: &mut [u8], head: usize) {
    let mut hi = 0u32;
    for j in 0..16 {
        y[head + 4 + j] = (l[j] & 15) | ((l[j + 16] & 15) << 4);
        hi |= ((l[j] as u32 & 16) >> 4) << j;
        hi |= ((l[j + 16] as u32 & 16) >> 4) << (j + 16);
    }
    y[head..head + 4].copy_from_slice(&hi.to_le_bytes());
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
