//! Moved out of the parent module by STRA-338: fn iq4, fn row_without_iq.

#[allow(unused_imports)]
use super::*;

pub(super) fn iq4(kind: Kind, x: &[f32], y: &mut [u8], qw: Option<&[f32]>, ntry: i32) {
    let n = x.len();
    let nb = n / 32;
    let mut sigma = 0.0;
    for &v in x {
        sigma += v * v;
    }
    sigma *= 2.0 / n as f32;
    let mut l = [0u8; 256];
    let mut scales = [0.0; 8];
    let (mut maxs, mut amax) = (0.0, 0.0);
    y.fill(0);
    put_h(y, 0, 0.0);
    let values = &super::super::rust_codebooks::KVALUES_IQ4NL;
    for k in 0..nb {
        let xb = &x[k * 32..k * 32 + 32];
        let w: [f32; 32] = std::array::from_fn(|j| {
            if let Some(q) = qw { q[k * 32 + j] * (sigma + xb[j] * xb[j]).sqrt() } else { xb[j] * xb[j] }
        });
        let (a, max) = max_signed(xb);
        if a < EPS {
            scales[k] = 0.0;
            continue;
        }
        let mut d = if ntry > 0 { -max / values[0] as f32 } else { max / values[0] as f32 };
        let mut inv = 1.0 / d;
        let (mut sx, mut s2) = (0.0, 0.0);
        for j in 0..32 {
            let q = best_iq4(inv * xb[j]);
            l[k * 32 + j] = q;
            let q = values[q as usize] as f32;
            sx += w[j] * q * xb[j];
            s2 += w[j] * q * q;
        }
        d = if s2 > 0.0 { sx / s2 } else { 0.0 };
        let mut best = d * sx;
        for itry in -ntry..=ntry {
            inv = (itry as f32 + values[0] as f32) / max;
            sx = 0.0;
            s2 = 0.0;
            for j in 0..32 {
                let q = values[best_iq4(inv * xb[j]) as usize] as f32;
                sx += w[j] * q * xb[j];
                s2 += w[j] * q * q;
            }
            if s2 > 0.0 && sx * sx > best * s2 {
                d = sx / s2;
                best = d * sx;
            }
        }
        scales[k] = d;
        if d.abs() > amax {
            amax = d.abs();
            maxs = d;
        }
    }
    let head = if kind == Kind::Iq4Xs {
        let d = -maxs / 32.0;
        put_h(y, 0, d);
        let inv = if d != 0.0 { 1.0 / d } else { 0.0 };
        let mut high = 0u16;
        for k in 0..nb {
            let s = nearest(inv * scales[k]).clamp(-32, 31);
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
    } else {
        put_h(y, 0, scales[0]);
        if ntry > 0 {
            let inv = if scales[0] != 0.0 { 1.0 / scales[0] } else { 0.0 };
            for j in 0..n {
                l[j] = best_iq4(inv * x[j]);
            }
        }
        2
    };
    for k in 0..nb {
        pack4(&l[k * 32..k * 32 + 32], &mut y[head + k * 16..head + (k + 1) * 16]);
    }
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
    let mut sum = 0.0;
    for &v in x {
        sum += v * v;
    }
    let sigma = sum / x.len() as f32;
    for (i, (x, y)) in x.chunks_exact(q).zip(y.chunks_exact_mut(b)).enumerate() {
        let w = qw.map(|w| &w[i * q..(i + 1) * q]);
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
            Kind::Iq4Nl | Kind::Iq4Xs => iq4(kind, x, y, w, if reference_iq4 && kind == Kind::Iq4Nl { -1 } else { 7 }),
            _ => return Ok(false),
        }
    }
    Ok(true)
}
