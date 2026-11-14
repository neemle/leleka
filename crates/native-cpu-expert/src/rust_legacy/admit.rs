//! Legacy planar expert entry points: row-range gate/up and down passes, the whole multi-token expert call, and
//! the scalar benchmark; each first admits blob size, row bounds, activation chunk count and CPU support.

use super::{
    ActQ, BLOB, D_CODES, D_SCALES, Error, FF, GU_SCALES, GateUpOut, H, MAX_ROWS, PlanarActivation, PlanarScratch,
    Result, act_refs, down_row, gate_up_pair, half, legacy_supported, oracle_q8_zero_enabled, silu, whole_single,
};

/// The output width of a legacy row-range entry point and the chunk count its activations must have.
#[derive(Clone, Copy)]
pub(super) struct RowSpace {
    pub(super) width: usize,
    pub(super) chunks: i32,
}
pub(super) fn admit(
    blob: &[u8],
    a: &[&PlanarActivation],
    out: &[&mut [f32]],
    space: RowSpace,
    rows: std::ops::Range<usize>,
) -> Result<()> {
    let RowSpace { width, chunks } = space;
    let (r0, r1) = (rows.start, rows.end);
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
    admit(blob, a, out, RowSpace { width: FF, chunks: 80 }, r0..r1)?;
    let empty = ActQ::default();
    let aa = act_refs(a, &empty);
    let n = a.len();
    let mut g = [0.0; MAX_ROWS];
    let mut u = [0.0; MAX_ROWS];
    // Original row-range APIs always use row_dot, even in oracle activation mode.
    for r in r0..r1 {
        gate_up_pair(blob, r, &aa[..n], GateUpOut { g: &mut g[..n], u: &mut u[..n] }, false);
        for t in 0..n {
            out[t][r] = silu(g[t], u[t]);
        }
    }
    Ok(())
}
pub fn down_rows(blob: &[u8], a: &[&PlanarActivation], out: &mut [&mut [f32]], r0: usize, r1: usize) -> Result<()> {
    admit(blob, a, out, RowSpace { width: H, chunks: 20 }, r0..r1)?;
    let empty = ActQ::default();
    let aa = act_refs(a, &empty);
    let n = a.len();
    let mut v = [0.0; MAX_ROWS];
    for r in r0..r1 {
        down_row(blob, r, &aa[..n], &mut v[..n], false);
        for t in 0..n {
            out[t][r] = v[t];
        }
    }
    Ok(())
}
/// Shape and CPU admission of a whole multi-token expert call.
fn admit_expert(blob: &[u8], a: &[&PlanarActivation], out: &[&mut [f32]]) -> Result<()> {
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
    Ok(())
}
/// Gate/up pass of an eight-row-or-fewer multi call: the SiLU product of every hidden row into `scratch.ff`.
fn hidden_rows(blob: &[u8], aa: &[&ActQ], scratch: &mut PlanarScratch, oracle: bool) {
    let n = aa.len();
    let mut g = [0.0; MAX_ROWS];
    let mut u = [0.0; MAX_ROWS];
    for r in 0..FF {
        gate_up_pair(blob, r, aa, GateUpOut { g: &mut g[..n], u: &mut u[..n] }, oracle);
        for t in 0..n {
            scratch.ff[t][r] = silu(g[t], u[t]);
        }
    }
}
/// Down pass of a multi call against the requantized hidden rows `aa`, into the token outputs.
fn output_rows(blob: &[u8], aa: &[&ActQ], out: &mut [&mut [f32]], oracle: bool) {
    let n = aa.len();
    let mut g = [0.0; MAX_ROWS];
    for r in 0..H {
        down_row(blob, r, aa, &mut g[..n], oracle);
        for t in 0..n {
            out[t][r] = g[t];
        }
    }
}
pub fn expert_quantized(
    blob: &[u8],
    a: &[&PlanarActivation],
    out: &mut [&mut [f32]],
    scratch: &mut PlanarScratch,
) -> Result<()> {
    // The Original multi entry falls back to complete per-token experts for
    // oracle mode or a call wider than its eight-row multi scratch.
    admit_expert(blob, a, out)?;
    let oracle = oracle_q8_zero_enabled();
    if oracle || a.len() > MAX_ROWS {
        for t in 0..a.len() {
            whole_single(blob, a[t], out[t], &mut scratch.single);
        }
        return Ok(());
    }
    let n = a.len();
    let empty = ActQ::default();
    let mut aa = act_refs(a, &empty);
    hidden_rows(blob, &aa[..n], scratch, oracle);
    for t in 0..n {
        scratch.a2[t].quantize(&scratch.ff[t])?;
    }
    for t in 0..n {
        aa[t] = &scratch.a2[t].0;
    }
    output_rows(blob, &aa[..n], out, oracle);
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
/// Overwrite `values` with the dequantized activation `scale * q` (the scalar reference's quantized operand).
fn dequantize(a: &PlanarActivation, values: &mut [f32]) {
    for (i, v) in values.iter_mut().enumerate() {
        *v = a.0.scale[i / 32] * a.0.q[i] as f32;
    }
}
/// Ternary weight `{-1, 0, 1, 2}` (as a float) at position `j` of block `b` of the row starting at `row_at`.
fn trit(blob: &[u8], row_at: usize, b: usize, j: usize) -> f32 {
    (((blob[row_at + b * 16 + j / 4] >> (2 * (j % 4))) & 3) as i32 - 1) as f32
}
/// The scalar gate/up pass: `silu(gate . input, up . input)` of every hidden row.
fn scalar_gate_up(blob: &[u8], input: &[f32]) -> [f32; FF] {
    let mut ff = [0.0; FF];
    for r in 0..FF {
        let mut sg = 0.0;
        let mut su = 0.0;
        for b in 0..40 {
            let dg = half(&blob[GU_SCALES + 2 * r * 80 + 2 * b..]);
            let du = half(&blob[GU_SCALES + (2 * r + 1) * 80 + 2 * b..]);
            for j in 0..64 {
                let o = b * 64 + j;
                sg += trit(blob, 2 * r * 640, b, j) * dg * input[o];
                su += trit(blob, (2 * r + 1) * 640, b, j) * du * input[o];
            }
        }
        ff[r] = silu(sg, su);
    }
    ff
}
/// The scalar down pass over the hidden row `ff`.
fn scalar_down(blob: &[u8], ff: &[f32; FF], out: &mut [f32]) {
    for (r, value) in out.iter_mut().enumerate() {
        let mut sum = 0.0;
        for b in 0..10 {
            let d = half(&blob[D_SCALES + r * 20 + 2 * b..]);
            for j in 0..64 {
                sum += trit(blob, D_CODES + r * 160, b, j) * d * ff[b * 64 + j];
            }
        }
        *value = sum;
    }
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
        dequantize(&a, &mut xq);
        &xq[..]
    } else {
        x
    };
    let mut ff = scalar_gate_up(blob, input);
    if quantized {
        a.quantize(&ff)?;
        dequantize(&a, &mut ff);
    }
    scalar_down(blob, &ff, out);
    Ok(())
}
