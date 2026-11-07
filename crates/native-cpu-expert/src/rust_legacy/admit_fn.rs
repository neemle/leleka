//! Planar Q2 entry points: the admission checks, the row-range gate/up and down, and the whole-expert entries.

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
    let aa = activation_refs(a.iter().copied(), &empty);
    let mut g = [0.0; MAX_ROWS];
    let mut u = [0.0; MAX_ROWS];
    // Original row-range APIs always use row_dot, even in oracle activation mode.
    for r in r0..r1 {
        gate_row(blob, r, &aa[..a.len()], &mut g[..a.len()], false);
        up_row(blob, r, &aa[..a.len()], &mut u[..a.len()], false);
        store_silu_cells(out, r, &g[..a.len()], &u[..a.len()]);
    }
    Ok(())
}
pub fn down_rows(blob: &[u8], a: &[&PlanarActivation], out: &mut [&mut [f32]], r0: usize, r1: usize) -> Result<()> {
    admit(blob, a, out, H, 20, r0, r1)?;
    let empty = ActQ::default();
    let aa = activation_refs(a.iter().copied(), &empty);
    let mut v = [0.0; MAX_ROWS];
    for r in r0..r1 {
        down_row(blob, r, &aa[..a.len()], &mut v[..a.len()], false);
        store_cells(out, r, &v[..a.len()]);
    }
    Ok(())
}
/// The checks of a whole-expert call: shapes (any token count), then the CPU gate.
fn admit_whole(blob: &[u8], a: &[&PlanarActivation], out: &[&mut [f32]]) -> Result<()> {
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
/// Gate/up of every row for `aa.len()` tokens: the hidden activation `silu(gate) * up` into `ff[token][row]`.
fn fill_hidden(blob: &[u8], aa: &[&ActQ], oracle: bool, ff: &mut [[f32; FF]; MAX_ROWS]) {
    let mut g = [0.0; MAX_ROWS];
    let mut u = [0.0; MAX_ROWS];
    for r in 0..FF {
        gate_row(blob, r, aa, &mut g[..aa.len()], oracle);
        up_row(blob, r, aa, &mut u[..aa.len()], oracle);
        for ((cells, g), u) in ff.iter_mut().zip(&g[..aa.len()]).zip(&u[..aa.len()]) {
            cells[r] = silu(*g, *u);
        }
    }
}
/// Down projection of every row for `aa.len()` tokens into `out[token][row]`.
fn fill_output(blob: &[u8], aa: &[&ActQ], oracle: bool, out: &mut [&mut [f32]]) {
    let mut v = [0.0; MAX_ROWS];
    for r in 0..H {
        down_row(blob, r, aa, &mut v[..aa.len()], oracle);
        store_cells(out, r, &v[..aa.len()]);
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
    admit_whole(blob, a, out)?;
    let oracle = oracle_q8_zero_enabled();
    if oracle || a.len() > MAX_ROWS {
        for t in 0..a.len() {
            whole_single(blob, a[t], out[t], &mut scratch.single);
        }
        return Ok(());
    }
    let empty = ActQ::default();
    fill_hidden(blob, &activation_refs(a.iter().copied(), &empty)[..a.len()], oracle, &mut scratch.ff);
    for t in 0..a.len() {
        scratch.a2[t].quantize(&scratch.ff[t])?;
    }
    fill_output(blob, &activation_refs(scratch.a2[..a.len()].iter(), &empty)[..a.len()], oracle, out);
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
/// Replace `values` by their dequantized form `scale * code` under the quantization of `a`.
fn dequantize(a: &PlanarActivation, values: &mut [f32]) {
    for (i, v) in values.iter_mut().enumerate() {
        *v = a.0.scale[i / 32] * a.0.q[i] as f32;
    }
}
/// The ternary weight `code - 1` of the two-bit code `j` of `byte` (four codes per byte, low bits first).
fn ternary(byte: u8, j: usize) -> f32 {
    (((byte >> (2 * (j % 4))) & 3) as i32 - 1) as f32
}
/// Scalar gate and up dot of row `r` against `input`, combined as `silu(gate) * up`.
fn scalar_hidden(blob: &[u8], r: usize, input: &[f32]) -> f32 {
    let mut sg = 0.0;
    let mut su = 0.0;
    for b in 0..40 {
        let dg = half(&blob[GU_SCALES + 2 * r * 80 + 2 * b..]);
        let du = half(&blob[GU_SCALES + (2 * r + 1) * 80 + 2 * b..]);
        for j in 0..64 {
            let o = b * 64 + j;
            sg += ternary(blob[2 * r * 640 + b * 16 + j / 4], j) * dg * input[o];
            su += ternary(blob[(2 * r + 1) * 640 + b * 16 + j / 4], j) * du * input[o];
        }
    }
    silu(sg, su)
}
/// Scalar down dot of row `r` against the hidden activation `ff`.
fn scalar_output(blob: &[u8], r: usize, ff: &[f32; FF]) -> f32 {
    let mut sum = 0.0;
    for b in 0..10 {
        let d = half(&blob[D_SCALES + r * 20 + 2 * b..]);
        for j in 0..64 {
            sum += ternary(blob[D_CODES + r * 160 + b * 16 + j / 4], j) * d * ff[b * 64 + j];
        }
    }
    sum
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
    let mut ff = [0.0; FF];
    for (r, cell) in ff.iter_mut().enumerate() {
        *cell = scalar_hidden(blob, r, input);
    }
    if quantized {
        a.quantize(&ff)?;
        dequantize(&a, &mut ff);
    }
    for (r, value) in out.iter_mut().enumerate() {
        *value = scalar_output(blob, r, &ff);
    }
    Ok(())
}
