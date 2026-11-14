//! IQ3 (XXS/S) and IQ2_S quantizers sharing the Iq3Out packer, plus the value/index pair sort helpers (pairs,
//! compare_pair) used by the sorted-split searches.

use super::alloc::{Block, Trial, fix_groups, flip, search_scale, sum_sq, vmax, weights};
use super::{Grid, Kind, Pair, Result, nearest, put_h, qsort};

/// The packed output of the IQ3 quantizers while the blocks are being fitted.
struct Iq3Out {
    scales: [f32; 8],
    flags: [u32; 8],
    q3: [u8; 104],
}
/// The fitted levels and sign bytes of block `ib`.
struct BlockFit<'a> {
    ib: usize,
    l: &'a [i8; 32],
    sign: &'a [u8; 4],
}
impl Iq3Out {
    /// Stores the grid indices and signs of the block `fit` describes.
    fn store(&mut self, g: &Grid, full: bool, y: &mut [u8], fit: BlockFit) -> Result<()> {
        let BlockFit { ib, l, sign } = fit;
        for k in 0..8 {
            let index = g.index(&l[k * 4..k * 4 + 4])?;
            self.q3[ib * 8 + k] = index as u8;
            if full {
                y[66 + ib] |= ((index >> 8) as u8) << k;
            }
        }
        if full {
            y[74 + ib * 4..78 + ib * 4].copy_from_slice(sign);
        } else {
            self.flags[ib] =
                sign[0] as u32 | ((sign[1] as u32) << 7) | ((sign[2] as u32) << 14) | ((sign[3] as u32) << 21);
        }
        Ok(())
    }
    /// Writes the super-block scale, the block scale levels and the packed indices and flags.
    fn finish(&mut self, full: bool, y: &mut [u8], maxs: f32) {
        let d = maxs / 31.0;
        put_h(y, d * if full { 1.033 } else { 1.0125 });
        let inv = 1.0 / d;
        for ib in 0..8 {
            let s = nearest(0.5 * (inv * self.scales[ib] - 1.0)).clamp(0, 15) as u8;
            if full {
                y[106 + ib / 2] |= s << (4 * (ib % 2));
            } else {
                self.flags[ib] |= (s as u32) << 28;
            }
        }
        y[2..66].copy_from_slice(&self.q3[..64]);
        if !full {
            for (i, v) in self.flags.into_iter().enumerate() {
                y[66 + i * 4..70 + i * 4].copy_from_slice(&v.to_le_bytes());
            }
        }
    }
}
pub(super) fn iq3(g: &Grid, kind: Kind, x: &[f32], y: &mut [u8], qw: Option<&[f32]>) -> Result<()> {
    let full = kind == Kind::Iq3S;
    let mut out = Iq3Out { scales: [0.0; 8], flags: [0u32; 8], q3: [0u8; 104] };
    y.fill(0);
    let sigma = 2.0 * sum_sq(x) / 256.0;
    let mut maxs = 0.0;
    for ib in 0..8 {
        let at = ib * 32;
        let qb = qw.map(|q| &q[at..at + 32]);
        let Some((scale, l, sign)) = iq3_block(g, full, (&x[at..at + 32], qb), sigma) else { continue };
        out.store(g, full, y, BlockFit { ib, l: &l, sign: &sign })?;
        out.scales[ib] = scale;
        if scale > maxs {
            maxs = scale;
        }
    }
    if maxs == 0.0 {
        return Ok(());
    }
    out.finish(full, y, maxs);
    Ok(())
}
/// (scale, levels, sign bytes) of one block of 32; None for a block that stays empty. `xq` is (x, imatrix).
fn iq3_block(g: &Grid, full: bool, xq: (&[f32], Option<&[f32]>), sigma: f32) -> Option<(f32, [i8; 32], [u8; 4])> {
    let (xb, qb) = xq;
    let b = Block::<32>::new(xb, weights(xb, qb, sigma, |v| v * v), !full);
    let max = vmax(&b.xv);
    if (full && max == 0.0) || (!full && max < 1e-8) {
        return None;
    }
    let trial = Trial { centre: 15.0, step: 0.2, tries: if full { 9 } else { 15 }, levels: 8 };
    let mut fit = search_scale::<32, 8>(g, &b, max, trial, [!full; 8]);
    fix_groups(g, &b, &mut fit, !full, 8);
    let mut sign = b.sign;
    if fit.scale < 0.0 {
        fit.scale = -fit.scale;
        flip(&mut sign, if full { 255 } else { 127 });
    }
    Some((fit.scale, fit.l, sign))
}
pub(super) fn iq2_s(g: &Grid, x: &[f32], y: &mut [u8], qw: Option<&[f32]>) -> Result<()> {
    let mut scales = [0.0; 16];
    y.fill(0);
    let sigma = 2.0 * sum_sq(x) / 256.0;
    let mut maxs = 0.0;
    for ib in 0..16 {
        let at = ib * 16;
        let qb = qw.map(|q| &q[at..at + 16]);
        let Some((scale, l, sign)) = iq2_s_block(g, (&x[at..at + 16], qb), sigma) else { continue };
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
    if maxs != 0.0 {
        iq2_s_finish(y, &scales, maxs);
    }
    Ok(())
}
/// Writes the super-block scale and the block scale levels.
fn iq2_s_finish(y: &mut [u8], scales: &[f32; 16], maxs: f32) {
    let d = maxs / 31.0;
    put_h(y, d * 0.9875);
    let inv = 1.0 / d;
    for ib in 0..16 {
        let s = nearest(0.5 * (inv * scales[ib] - 1.0)).clamp(0, 15) as u8;
        y[74 + ib / 2] |= s << (4 * (ib % 2));
    }
}
/// (scale, levels, sign bytes) of one block of 16; None for a block that stays empty. `xq` is (x, imatrix).
fn iq2_s_block(g: &Grid, xq: (&[f32], Option<&[f32]>), sigma: f32) -> Option<(f32, [i8; 16], [u8; 4])> {
    let (xb, qb) = xq;
    let b = Block::<16>::new(xb, weights(xb, qb, sigma, |v| 0.25 * sigma + v * v), false);
    let max = vmax(&b.xv);
    if max < 1e-8 {
        return None;
    }
    let trial = Trial { centre: 5.0, step: 0.1, tries: 9, levels: 3 };
    let mut fit = search_scale::<16, 2>(g, &b, max, trial, [true; 2]);
    fix_groups(g, &b, &mut fit, true, 3);
    let mut sign = b.sign;
    if fit.scale < 0.0 {
        fit.scale = -fit.scale;
        flip(&mut sign[..2], 255);
    }
    Some((fit.scale, fit.l, sign))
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
    // SAFETY: `p` is N initialized repr(C) Pair values and compare_pair reads exactly two of them; qsort retains
    // nothing. NaN keys make the comparator inconsistent and can only mis-order the (<= 256 B) array.
    unsafe {
        qsort(p.as_mut_ptr().cast(), N, std::mem::size_of::<Pair>(), compare_pair);
    }
    p
}
