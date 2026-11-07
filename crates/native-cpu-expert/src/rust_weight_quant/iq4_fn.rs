//! Moved out of the parent module by STRA-338: fn iq4, fn row_without_iq.

#[allow(unused_imports)]
use super::*;

const IQ4_VALUES: &[i8; 16] = &super::super::rust_codebooks::KVALUES_IQ4NL;

/// The levels of up to eight 32-element blocks with their scales and the scale of largest magnitude.
struct Iq4Fit {
    l: [u8; 256],
    scales: [f32; 8],
    maxs: f32,
}
fn iq4_weights(xb: &[f32], qw: Option<&[f32]>, k: usize, sigma: f32) -> [f32; 32] {
    std::array::from_fn(
        |j| {
            if let Some(q) = qw { q[k * 32 + j] * (sigma + xb[j] * xb[j]).sqrt() } else { xb[j] * xb[j] }
        },
    )
}
/// `sum(w*q*x)` and `sum(w*q*q)` of the codebook levels nearest to `inv * xb`.
fn iq4_sums(xb: &[f32], w: &[f32; 32], inv: f32) -> (f32, f32) {
    let (mut sx, mut s2) = (0.0, 0.0);
    for j in 0..32 {
        let q = IQ4_VALUES[best_iq4(inv * xb[j]) as usize] as f32;
        sx += w[j] * q * xb[j];
        s2 += w[j] * q * q;
    }
    (sx, s2)
}
fn iq4_assign_levels(xb: &[f32], inv: f32, l: &mut [u8]) {
    for j in 0..32 {
        l[j] = best_iq4(inv * xb[j]);
    }
}
/// Scale of the first guess (levels written to `l`) improved by the `ntry` neighbouring inverse scales.
fn iq4_fit_block(xb: &[f32], w: &[f32; 32], max: f32, ntry: i32, l: &mut [u8]) -> f32 {
    let mut d = if ntry > 0 { -max / IQ4_VALUES[0] as f32 } else { max / IQ4_VALUES[0] as f32 };
    let inv = 1.0 / d;
    iq4_assign_levels(xb, inv, l);
    let (sx, s2) = iq4_sums(xb, w, inv);
    d = if s2 > 0.0 { sx / s2 } else { 0.0 };
    let mut best = d * sx;
    for itry in -ntry..=ntry {
        let inv = (itry as f32 + IQ4_VALUES[0] as f32) / max;
        let (sx, s2) = iq4_sums(xb, w, inv);
        if s2 > 0.0 && sx * sx > best * s2 {
            d = sx / s2;
            best = d * sx;
        }
    }
    d
}
fn iq4_fit_blocks(x: &[f32], qw: Option<&[f32]>, sigma: f32, ntry: i32) -> Iq4Fit {
    let mut f = Iq4Fit { l: [0; 256], scales: [0.0; 8], maxs: 0.0 };
    let mut amax = 0.0;
    for k in 0..x.len() / 32 {
        let xb = &x[k * 32..k * 32 + 32];
        let w = iq4_weights(xb, qw, k, sigma);
        let (a, max) = max_signed(xb);
        if a < EPS {
            f.scales[k] = 0.0;
            continue;
        }
        let d = iq4_fit_block(xb, &w, max, ntry, &mut f.l[k * 32..k * 32 + 32]);
        f.scales[k] = d;
        if d.abs() > amax {
            amax = d.abs();
            f.maxs = d;
        }
    }
    f
}
/// Re-derives the levels of block `k` against the stored scale `ds`.
fn iq4_xs_levels(x: &[f32], l: &mut [u8; 256], k: usize, ds: f32) {
    let di = if ds != 0.0 { 1.0 / ds } else { 0.0 };
    for j in 0..32 {
        l[k * 32 + j] = best_iq4(di * x[k * 32 + j]);
    }
}
fn iq4_xs_put_scale(y: &mut [u8], k: usize, code: u8) {
    if k.is_multiple_of(2) {
        y[4 + k / 2] = code & 15;
    } else {
        y[4 + k / 2] |= (code & 15) << 4;
    }
}
/// IQ4_XS header: the super-block scale, the 6-bit block scales and the levels re-derived against them.
fn iq4_xs_head(x: &[f32], y: &mut [u8], f: &mut Iq4Fit) -> usize {
    let d = -f.maxs / 32.0;
    put_h(y, 0, d);
    let inv = if d != 0.0 { 1.0 / d } else { 0.0 };
    let mut high = 0u16;
    for k in 0..x.len() / 32 {
        let s = nearest(inv * f.scales[k]).clamp(-32, 31);
        iq4_xs_levels(x, &mut f.l, k, d * s as f32);
        let code = (s + 32) as u8;
        iq4_xs_put_scale(y, k, code);
        high |= ((code >> 4) as u16) << (2 * k);
    }
    y[2..4].copy_from_slice(&high.to_le_bytes());
    8
}
/// IQ4_NL header: the single block scale; the levels are re-derived against it only for the searched fit.
fn iq4_nl_head(x: &[f32], y: &mut [u8], f: &mut Iq4Fit, ntry: i32) -> usize {
    put_h(y, 0, f.scales[0]);
    if ntry > 0 {
        let inv = if f.scales[0] != 0.0 { 1.0 / f.scales[0] } else { 0.0 };
        for (l, &v) in f.l.iter_mut().zip(x) {
            *l = best_iq4(inv * v);
        }
    }
    2
}
pub(super) fn iq4(kind: Kind, x: &[f32], y: &mut [u8], qw: Option<&[f32]>, ntry: i32) {
    let mut sigma = sum_squares(x);
    sigma *= 2.0 / x.len() as f32;
    y.fill(0);
    put_h(y, 0, 0.0);
    let mut f = iq4_fit_blocks(x, qw, sigma, ntry);
    let head = if kind == Kind::Iq4Xs { iq4_xs_head(x, y, &mut f) } else { iq4_nl_head(x, y, &mut f, ntry) };
    for k in 0..x.len() / 32 {
        pack4(&f.l[k * 32..k * 32 + 32], &mut y[head + k * 16..head + (k + 1) * 16]);
    }
}
fn validate_row_shape(kind: Kind, x: &[f32], y: &[u8], qw: Option<&[f32]>) -> Result<()> {
    if kind.row_bytes(x.len())? != y.len() || qw.is_some_and(|q| q.len() != x.len()) {
        return Err(Error::Shape);
    }
    Ok(())
}
/// Search width of the IQ4 scale: the reference IQ4_NL path takes none.
fn iq4_tries(kind: Kind, reference_iq4: bool) -> i32 {
    if reference_iq4 && kind == Kind::Iq4Nl { -1 } else { 7 }
}
/// Quantizes one block of a non-IQ-grid kind; `false` when the kind belongs to the grid module.
fn quantize_block(kind: Kind, x: &[f32], y: &mut [u8], w: Option<&[f32]>, sigma: f32, reference_iq4: bool) -> bool {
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
        Kind::Iq4Nl | Kind::Iq4Xs => iq4(kind, x, y, w, iq4_tries(kind, reference_iq4)),
        _ => return false,
    }
    true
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
    validate_row_shape(kind, x, y, qw)?;
    let (q, b) = kind.block();
    let sigma = sum_squares(x) / x.len() as f32;
    for (i, (x, y)) in x.chunks_exact(q).zip(y.chunks_exact_mut(b)).enumerate() {
        let w = qw.map(|w| &w[i * q..(i + 1) * q]);
        if !quantize_block(kind, x, y, w, sigma, reference_iq4) {
            return Ok(false);
        }
    }
    Ok(true)
}
