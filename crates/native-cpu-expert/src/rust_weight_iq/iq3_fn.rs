//! Moved out of the parent module by STRA-338: fn iq3, fn iq2_s, fn compare_pair, fn pairs.

#[allow(unused_imports)]
use super::*;

/// One fitted IQ3 sub-block of 32 values: levels, sign bytes and scale.
struct Iq3Block {
    l: [i8; 32],
    sign: [u8; 4],
    scale: f32,
}
fn iq3_block(g: &Grid, full: bool, xb: &[f32], at: usize, qw: Option<&[f32]>, sigma: f32) -> Option<Iq3Block> {
    let w: [f32; 32] = block_weights(xb, at, qw, sigma, |i| xb[i] * xb[i]);
    let wa = square_roots(&w);
    let (xv, mut sign) = signs::<32>(xb, &w, !full);
    let max = max_value(&xv);
    if (full && max == 0.0) || (!full && max < 1e-8) {
        return None;
    }
    let b = Folded { xv: &xv, w: &w, wa: &wa };
    let tries = if full { 9 } else { 15 };
    let mut fit = search_scale(g, &b, max, &Plan { center: 15.0, step: 0.2, tries, top: 8 }, [!full; 8]);
    refit_off_grid(g, &b, &mut fit, 8, full);
    if fit.scale < 0.0 {
        fit.scale = -fit.scale;
        negate_signs(&mut sign, if full { 255 } else { 127 });
    }
    Some(Iq3Block { l: fit.l, sign, scale: fit.scale })
}
/// Writes the low index bytes of sub-block `ib` to `q3` (and the ninth bits to `y` for IQ3_S).
fn iq3_put_indices(g: &Grid, y: &mut [u8], q3: &mut [u8; 104], full: bool, ib: usize, l: &[i8; 32]) -> Result<()> {
    for k in 0..8 {
        let index = g.index(&l[k * 4..k * 4 + 4])?;
        q3[ib * 8 + k] = index as u8;
        if full {
            y[66 + ib] |= ((index >> 8) as u8) << k;
        }
    }
    Ok(())
}
/// IQ3_S keeps the sign bytes as they are, IQ3_XXS packs four 7-bit groups into one word.
fn iq3_put_signs(y: &mut [u8], flags: &mut [u32; 8], full: bool, ib: usize, sign: &[u8; 4]) {
    if full {
        y[74 + ib * 4..78 + ib * 4].copy_from_slice(sign);
    } else {
        flags[ib] = sign[0] as u32 | ((sign[1] as u32) << 7) | ((sign[2] as u32) << 14) | ((sign[3] as u32) << 21);
    }
}
/// Adds the 4-bit sub-block scale codes and writes the index bytes (and the IQ3_XXS words).
fn iq3_finish(y: &mut [u8], q3: &[u8; 104], flags: &mut [u32; 8], (scales, maxs): (&[f32; 8], f32), full: bool) {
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
        for (i, v) in flags.iter().enumerate() {
            y[66 + i * 4..70 + i * 4].copy_from_slice(&v.to_le_bytes());
        }
    }
}
pub(super) fn iq3(g: &Grid, kind: Kind, x: &[f32], y: &mut [u8], qw: Option<&[f32]>) -> Result<()> {
    let full = kind == Kind::Iq3S;
    let mut scales = [0.0; 8];
    let mut flags = [0u32; 8];
    let mut q3 = [0u8; 104];
    y.fill(0);
    let sigma = 2.0 * sum_squares(x) / 256.0;
    let mut maxs = 0.0;
    for (ib, scale) in scales.iter_mut().enumerate() {
        let at = ib * 32;
        let Some(b) = iq3_block(g, full, &x[at..at + 32], at, qw, sigma) else { continue };
        iq3_put_indices(g, y, &mut q3, full, ib, &b.l)?;
        iq3_put_signs(y, &mut flags, full, ib, &b.sign);
        *scale = b.scale;
        if b.scale > maxs {
            maxs = b.scale;
        }
    }
    if maxs == 0.0 {
        return Ok(());
    }
    iq3_finish(y, &q3, &mut flags, (&scales, maxs), full);
    Ok(())
}
/// One fitted IQ2_S sub-block of 16 values: levels, sign bytes and scale.
struct S2Block {
    l: [i8; 16],
    sign: [u8; 4],
    scale: f32,
}
fn s2_block(g: &Grid, xb: &[f32], at: usize, qw: Option<&[f32]>, sigma: f32) -> Option<S2Block> {
    let w: [f32; 16] = block_weights(xb, at, qw, sigma, |i| 0.25 * sigma + xb[i] * xb[i]);
    let wa = square_roots(&w);
    let (xv, mut sign) = signs::<16>(xb, &w, false);
    let max = max_value(&xv);
    if max < 1e-8 {
        return None;
    }
    let b = Folded { xv: &xv, w: &w, wa: &wa };
    let mut fit = search_scale(g, &b, max, &Plan { center: 5.0, step: 0.1, tries: 9, top: 3 }, [true; 2]);
    refit_off_grid(g, &b, &mut fit, 3, false);
    if fit.scale < 0.0 {
        fit.scale = -fit.scale;
        negate_signs(&mut sign[..2], 255);
    }
    Some(S2Block { l: fit.l, sign, scale: fit.scale })
}
/// Writes the index bytes, ninth bits and sign bytes of the two groups of sub-block `ib`.
fn s2_store(g: &Grid, y: &mut [u8], ib: usize, b: &S2Block) -> Result<()> {
    for k in 0..2 {
        let index = g.index(&b.l[k * 8..k * 8 + 8])?;
        let i8 = 2 * ib + k;
        y[2 + i8] = index as u8;
        y[66 + i8 / 4] |= ((index >> 8) as u8) << (2 * (i8 % 4));
        y[34 + i8] = b.sign[k];
    }
    Ok(())
}
/// Writes the super-block scale and the 4-bit sub-block scale codes.
fn s2_finish(y: &mut [u8], scales: &[f32; 16], maxs: f32) {
    let d = maxs / 31.0;
    put_h(y, d * 0.9875);
    let inv = 1.0 / d;
    for ib in 0..16 {
        let s = nearest(0.5 * (inv * scales[ib] - 1.0)).clamp(0, 15) as u8;
        y[74 + ib / 2] |= s << (4 * (ib % 2));
    }
}
pub(super) fn iq2_s(g: &Grid, x: &[f32], y: &mut [u8], qw: Option<&[f32]>) -> Result<()> {
    let mut scales = [0.0; 16];
    y.fill(0);
    let sigma = 2.0 * sum_squares(x) / 256.0;
    let mut maxs = 0.0;
    for (ib, scale) in scales.iter_mut().enumerate() {
        let at = ib * 16;
        let Some(b) = s2_block(g, &x[at..at + 16], at, qw, sigma) else { continue };
        s2_store(g, y, ib, &b)?;
        *scale = b.scale;
        if b.scale > maxs {
            maxs = b.scale;
        }
    }
    if maxs == 0.0 {
        return Ok(());
    }
    s2_finish(y, &scales, maxs);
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
    let mut p = std::array::from_fn(|j| Pair { value: x[j], index: j as i32 });
    // SAFETY: `p` is N initialized repr(C) Pair values and compare_pair reads exactly two of them;
    // qsort retains nothing. NaN keys make the comparator inconsistent and can only mis-order the
    // (<= 256 B) array.
    unsafe {
        qsort(p.as_mut_ptr().cast(), N, std::mem::size_of::<Pair>(), compare_pair);
    }
    p
}
