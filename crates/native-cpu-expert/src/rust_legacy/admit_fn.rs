//! Moved out of the parent module by STRA-338: fn admit, fn gate_up_rows, fn down_rows, fn expert_quantized, fn expert, fn expert_scalar.

#[allow(unused_imports)]
use super::*;

pub(super) fn admit(
    blob: &[u8],
    a: &[&PlanarActivation],
    out: &[&mut [f32]],
    width: usize,
    chunks: i32,
    r0: usize,
    r1: usize,
) -> Result<()> {
    if blob.len() != BLOB
        || a.is_empty()
        || a.len() > MAX_ROWS
        || a.len() != out.len()
        || r0 > r1
        || r1 > width
        || out.iter().any(|v| v.len() != width)
        || a.iter().any(|x| x.0.nchunks != chunks)
    {
        return Err(Error::Shape);
    }
    if !legacy_supported() {
        return Err(Error::Unsupported);
    }
    Ok(())
}
pub fn gate_up_rows(blob: &[u8], a: &[&PlanarActivation], out: &mut [&mut [f32]], r0: usize, r1: usize) -> Result<()> {
    admit(blob, a, out, FF, 80, r0, r1)?;
    let empty = ActQ::default();
    let mut aa = [&empty; MAX_ROWS];
    for t in 0..a.len() {
        aa[t] = &a[t].0;
    }
    let mut g = [0.0; MAX_ROWS];
    let mut u = [0.0; MAX_ROWS];
    // Original row-range APIs always use row_dot, even in oracle activation mode.
    for r in r0..r1 {
        row(
            &blob[(2 * r) * 640..(2 * r + 1) * 640],
            &blob[GU_SCALES + 2 * r * 80..GU_SCALES + (2 * r + 1) * 80],
            &aa[..a.len()],
            &mut g[..a.len()],
            false,
        );
        row(
            &blob[(2 * r + 1) * 640..(2 * r + 2) * 640],
            &blob[GU_SCALES + (2 * r + 1) * 80..GU_SCALES + (2 * r + 2) * 80],
            &aa[..a.len()],
            &mut u[..a.len()],
            false,
        );
        for t in 0..a.len() {
            out[t][r] = silu(g[t], u[t]);
        }
    }
    Ok(())
}
pub fn down_rows(blob: &[u8], a: &[&PlanarActivation], out: &mut [&mut [f32]], r0: usize, r1: usize) -> Result<()> {
    admit(blob, a, out, H, 20, r0, r1)?;
    let empty = ActQ::default();
    let mut aa = [&empty; MAX_ROWS];
    for t in 0..a.len() {
        aa[t] = &a[t].0;
    }
    let mut v = [0.0; MAX_ROWS];
    for r in r0..r1 {
        row(
            &blob[D_CODES + r * 160..D_CODES + (r + 1) * 160],
            &blob[D_SCALES + r * 20..D_SCALES + (r + 1) * 20],
            &aa[..a.len()],
            &mut v[..a.len()],
            false,
        );
        for t in 0..a.len() {
            out[t][r] = v[t];
        }
    }
    Ok(())
}
pub fn expert_quantized(
    blob: &[u8],
    a: &[&PlanarActivation],
    out: &mut [&mut [f32]],
    scratch: &mut PlanarScratch,
) -> Result<()> {
    // The Original multi entry falls back to complete per-token experts for
    // oracle mode or a call wider than its eight-row multi scratch.
    if blob.len() != BLOB
        || a.is_empty()
        || a.len() > i32::MAX as usize
        || a.len() != out.len()
        || out.iter().any(|v| v.len() != H)
        || a.iter().any(|x| x.0.nchunks != 80)
    {
        return Err(Error::Shape);
    }
    if !legacy_supported() {
        return Err(Error::Unsupported);
    }
    let oracle = oracle_q8_zero_enabled();
    if oracle || a.len() > MAX_ROWS {
        for t in 0..a.len() {
            whole_single(blob, a[t], out[t], &mut scratch.single);
        }
        return Ok(());
    }
    let empty = ActQ::default();
    let mut aa = [&empty; MAX_ROWS];
    for t in 0..a.len() {
        aa[t] = &a[t].0;
    }
    let mut g = [0.0; MAX_ROWS];
    let mut u = [0.0; MAX_ROWS];
    for r in 0..FF {
        row(
            &blob[(2 * r) * 640..(2 * r + 1) * 640],
            &blob[GU_SCALES + 2 * r * 80..GU_SCALES + (2 * r + 1) * 80],
            &aa[..a.len()],
            &mut g[..a.len()],
            oracle,
        );
        row(
            &blob[(2 * r + 1) * 640..(2 * r + 2) * 640],
            &blob[GU_SCALES + (2 * r + 1) * 80..GU_SCALES + (2 * r + 2) * 80],
            &aa[..a.len()],
            &mut u[..a.len()],
            oracle,
        );
        for t in 0..a.len() {
            scratch.ff[t][r] = silu(g[t], u[t]);
        }
    }
    for t in 0..a.len() {
        scratch.a2[t].quantize(&scratch.ff[t])?;
    }
    for t in 0..a.len() {
        aa[t] = &scratch.a2[t].0;
    }
    for r in 0..H {
        row(
            &blob[D_CODES + r * 160..D_CODES + (r + 1) * 160],
            &blob[D_SCALES + r * 20..D_SCALES + (r + 1) * 20],
            &aa[..a.len()],
            &mut g[..a.len()],
            oracle,
        );
        for t in 0..a.len() {
            out[t][r] = g[t];
        }
    }
    Ok(())
}
pub fn expert(blob: &[u8], x: &[f32], out: &mut [f32], scratch: &mut PlanarScratch) -> Result<()> {
    if x.len() != H {
        return Err(Error::Shape);
    }
    let mut a = PlanarActivation::default();
    a.quantize(x)?;
    expert_quantized(blob, &[&a], &mut [out], scratch)
}
/// Original scalar benchmark, deliberately distinct from VNNI evaluation order.
pub fn expert_scalar(blob: &[u8], x: &[f32], out: &mut [f32], quantized: bool) -> Result<()> {
    if blob.len() != BLOB || x.len() != H || out.len() != H {
        return Err(Error::Shape);
    }
    let mut xq = [0.0; H];
    let mut a = PlanarActivation::default();
    let input = if quantized {
        a.quantize(x)?;
        for (i, v) in xq.iter_mut().enumerate() {
            *v = a.0.scale[i / 32] * a.0.q[i] as f32;
        }
        &xq[..]
    } else {
        x
    };
    let mut ff = [0.0; FF];
    for r in 0..FF {
        let mut sg = 0.0;
        let mut su = 0.0;
        for b in 0..40 {
            let dg = half(&blob[GU_SCALES + 2 * r * 80 + 2 * b..]);
            let du = half(&blob[GU_SCALES + (2 * r + 1) * 80 + 2 * b..]);
            for j in 0..64 {
                let o = b * 64 + j;
                sg += (((blob[2 * r * 640 + b * 16 + j / 4] >> (2 * (j % 4))) & 3) as i32 - 1) as f32 * dg * input[o];
                su += (((blob[(2 * r + 1) * 640 + b * 16 + j / 4] >> (2 * (j % 4))) & 3) as i32 - 1) as f32
                    * du
                    * input[o];
            }
        }
        ff[r] = silu(sg, su);
    }
    if quantized {
        a.quantize(&ff)?;
        for (i, v) in ff.iter_mut().enumerate() {
            *v = a.0.scale[i / 32] * a.0.q[i] as f32;
        }
    }
    for (r, value) in out.iter_mut().enumerate() {
        let mut sum = 0.0;
        for b in 0..10 {
            let d = half(&blob[D_SCALES + r * 20 + 2 * b..]);
            for j in 0..64 {
                sum += (((blob[D_CODES + r * 160 + b * 16 + j / 4] >> (2 * (j % 4))) & 3) as i32 - 1) as f32
                    * d
                    * ff[b * 64 + j];
            }
        }
        *value = sum;
    }
    Ok(())
}
