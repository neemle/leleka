//! IQ4_XS and IQ4_NL quantizers (nonlinear 4-bit codebook, per-block scale search, packed 6-bit scales), and the
//! row driver that quantizes every non-IQ-grid kind, leaving the grid kinds to rust_weight_iq.

use super::nearest::sum_sq;
use super::{
    EPS, Error, Kind, Result, best_iq4, fp4, max_signed, nearest, pack4, put_h, q2k, q3k, q6k, q45k, small, ternary,
};

pub(super) fn iq4(kind: Kind, x: &[f32], y: &mut [u8], qw: Option<&[f32]>, ntry: i32) {
    let nb = x.len() / 32;
    let mut sigma = sum_sq(x);
    sigma *= 2.0 / x.len() as f32;
    let mut l = [0u8; 256];
    y.fill(0);
    put_h(y, 0, 0.0);
    let (scales, maxs) = iq4_search(x, &mut l, qw, (sigma, ntry));
    let head = if kind == Kind::Iq4Xs {
        iq4_xs_scales(x, y, &mut l, &scales[..nb], maxs)
    } else {
        iq4_nl_scale(x, y, &mut l, scales[0], ntry)
    };
    for k in 0..nb {
        pack4(&l[k * 32..k * 32 + 32], &mut y[head + k * 16..head + (k + 1) * 16]);
    }
}
/// The scale of each 32-value block (levels of that fit in `l`) and the scale of largest magnitude;
/// `fit` is (sigma, ntry).
fn iq4_search(x: &[f32], l: &mut [u8; 256], qw: Option<&[f32]>, fit: (f32, i32)) -> ([f32; 8], f32) {
    let (sigma, ntry) = fit;
    let mut scales = [0.0; 8];
    let (mut maxs, mut amax) = (0.0, 0.0);
    for k in 0..x.len() / 32 {
        let xb = &x[k * 32..k * 32 + 32];
        let w: [f32; 32] = std::array::from_fn(|j| {
            if let Some(q) = qw { q[k * 32 + j] * (sigma + xb[j] * xb[j]).sqrt() } else { xb[j] * xb[j] }
        });
        scales[k] = iq4_block(xb, &w, &mut l[k * 32..k * 32 + 32], ntry);
        if scales[k].abs() > amax {
            amax = scales[k].abs();
            maxs = scales[k];
        }
    }
    (scales, maxs)
}
/// The best scale of one block among the 2 * ntry + 1 tried; 0 for an all-zero block, whose levels stay untouched.
fn iq4_block(xb: &[f32], w: &[f32; 32], lb: &mut [u8], ntry: i32) -> f32 {
    let values = &super::super::rust_codebooks::KVALUES_IQ4NL;
    let (a, max) = max_signed(xb);
    if a < EPS {
        return 0.0;
    }
    let d = if ntry > 0 { -max / values[0] as f32 } else { max / values[0] as f32 };
    let inv = 1.0 / d;
    for j in 0..32 {
        lb[j] = best_iq4(inv * xb[j]);
    }
    let (sx, s2) = iq4_sums(xb, w, inv);
    let mut d = if s2 > 0.0 { sx / s2 } else { 0.0 };
    let mut best = d * sx;
    for itry in -ntry..=ntry {
        let inv = (itry as f32 + values[0] as f32) / max;
        let (sx, s2) = iq4_sums(xb, w, inv);
        if s2 > 0.0 && sx * sx > best * s2 {
            d = sx / s2;
            best = d * sx;
        }
    }
    d
}
/// The weighted sums (sum w*q*x, sum w*q*q) of the codebook values nearest to `inv * x`.
fn iq4_sums(xb: &[f32], w: &[f32; 32], inv: f32) -> (f32, f32) {
    let values = &super::super::rust_codebooks::KVALUES_IQ4NL;
    let (mut sx, mut s2) = (0.0, 0.0);
    for j in 0..32 {
        let q = values[best_iq4(inv * xb[j]) as usize] as f32;
        sx += w[j] * q * xb[j];
        s2 += w[j] * q * q;
    }
    (sx, s2)
}
/// IQ4_XS: the 6-bit block scales (low four bits in y[4..8], high two in y[2..4]) and the levels against them;
/// the offset of the packed levels.
fn iq4_xs_scales(x: &[f32], y: &mut [u8], l: &mut [u8; 256], scales: &[f32], maxs: f32) -> usize {
    let d = -maxs / 32.0;
    put_h(y, 0, d);
    let inv = if d != 0.0 { 1.0 / d } else { 0.0 };
    let mut high = 0u16;
    for (k, &scale) in scales.iter().enumerate() {
        let s = nearest(inv * scale).clamp(-32, 31);
        let ds = d * s as f32;
        let di = if ds != 0.0 { 1.0 / ds } else { 0.0 };
        for j in 0..32 {
            l[k * 32 + j] = best_iq4(di * x[k * 32 + j]);
        }
        let s = (s + 32) as u8;
        if k % 2 == 0 {
            y[4 + k / 2] = s & 15;
        } else {
            y[4 + k / 2] |= (s & 15) << 4;
        }
        high |= ((s >> 4) as u16) << (2 * k);
    }
    y[2..4].copy_from_slice(&high.to_le_bytes());
    8
}
/// IQ4_NL: the single scale; with `ntry > 0` the levels are redone against it. The offset of the packed levels.
fn iq4_nl_scale(x: &[f32], y: &mut [u8], l: &mut [u8; 256], scale: f32, ntry: i32) -> usize {
    put_h(y, 0, scale);
    if ntry > 0 {
        let inv = if scale != 0.0 { 1.0 / scale } else { 0.0 };
        for j in 0..x.len() {
            l[j] = best_iq4(inv * x[j]);
        }
    }
    2
}
/// Reference/weighted rows sharing one imatrix vector per row, as ggml_quantize_chunk.
/// IQ lookup quantizers are registered by the separate pinned grid module.
pub(in super::super) fn row_without_iq(
    kind: Kind,
    x: &[f32],
    y: &mut [u8],
    qw: Option<&[f32]>,
    reference_iq4: bool,
) -> Result<bool> {
    if kind.row_bytes(x.len())? != y.len() || qw.is_some_and(|q| q.len() != x.len()) {
        return Err(Error::Shape);
    }
    let (q, b) = kind.block();
    let sigma = sum_sq(x) / x.len() as f32;
    for (i, (x, y)) in x.chunks_exact(q).zip(y.chunks_exact_mut(b)).enumerate() {
        let w = qw.map(|w| &w[i * q..(i + 1) * q]);
        if !block_without_iq(kind, (x, y), w, sigma, reference_iq4) {
            return Ok(false);
        }
    }
    Ok(true)
}
/// Quantizes one block of a kind this module handles; false for a kind it does not (the IQ lookup quantizers).
/// `block` is (values, output).
fn block_without_iq(
    kind: Kind,
    block: (&[f32], &mut [u8]),
    w: Option<&[f32]>,
    sigma: f32,
    reference_iq4: bool,
) -> bool {
    let (x, y) = block;
    match kind {
        Kind::F32
        | Kind::F16
        | Kind::Bf16
        | Kind::Q1Zero
        | Kind::Q2Zero
        | Kind::Q4Zero
        | Kind::Q4One
        | Kind::Q5Zero
        | Kind::Q5One
        | Kind::Q8Zero => small(kind, x, y, w, sigma),
        Kind::MxFp4 | Kind::NvFp4 => fp4(kind, x, y),
        Kind::Tq1 | Kind::Tq2 => ternary(kind, x, y),
        Kind::Q2K => q2k(x, y, w),
        Kind::Q3K => q3k(x, y, w),
        Kind::Q4K | Kind::Q5K => q45k(kind == Kind::Q5K, x, y, w),
        Kind::Q6K => q6k(x, y, w),
        Kind::Iq4Nl | Kind::Iq4Xs => iq4(kind, x, y, w, iq4_ntry(kind, reference_iq4)),
        _ => return false,
    }
    true
}
/// Search width of the IQ4 quantizers: 7, or -1 for the reference IQ4_NL.
fn iq4_ntry(kind: Kind, reference_iq4: bool) -> i32 {
    if reference_iq4 && kind == Kind::Iq4Nl { -1 } else { 7 }
}
