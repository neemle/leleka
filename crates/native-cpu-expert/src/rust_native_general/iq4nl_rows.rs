//! Explicit row-range entry points for the IQ4_NL, K-quant gate/up and Q2 formats, the kind-support predicates and
//! the shape/CPU admission each performs before dispatching to the 256-bit or 512-bit leaves.

use super::{
    Error, Kind, NativeActivation, NativeFormat, Q8Zero, Result, check_gu, check_rows, check_weights, kq_dot, store,
    typed,
};

/// Admission of the IQ4_NL row API (shapes, activations, CPU); returns the row stride.
fn admit_iq4nl(
    weights: &[u8],
    width: usize,
    act: &[&NativeActivation],
    out: &[&mut [f32]],
    (r0, r1): (usize, usize),
) -> Result<usize> {
    if width == 0 {
        return Err(Error::Shape);
    }
    check_rows(act.len(), out.len(), r0, r1)?;
    let stride = check_weights(Kind::Iq4Nl, width, weights, out, r1)?;
    for a in act {
        a.check(Kind::Iq4Nl, width)?;
    }
    if !super::super::rust_simd::avx2_ok() {
        return Err(Error::Unsupported);
    }
    Ok(stride)
}
pub fn iq4nl_rows(
    weights: &[u8],
    width: usize,
    act: &[&NativeActivation],
    out: &mut [&mut [f32]],
    rows: std::ops::Range<usize>,
) -> Result<()> {
    let (r0, r1) = (rows.start, rows.end);
    let stride = admit_iq4nl(weights, width, act, out, (r0, r1))?;
    for base in (0..act.len()).step_by(8) {
        let act = &act[base..(base + 8).min(act.len())];
        // SAFETY: module header; avx2_ok() checked in admit_iq4nl; width % 32 == 0 via row_bytes().
        let a = unsafe { typed::<Q8Zero, 4096>(act, width / 32) };
        for r in r0..r1 {
            let mut v = [0.0; 8];
            let row = &weights[r * stride..(r + 1) * stride];
            // SAFETY: as above; `row` is one whole encoded row.
            unsafe { super::super::rust_iq::iq4nl(row, &a[..act.len()], &mut v[..act.len()], false) };
            store(out, base, r, &v[..act.len()]);
        }
    }
    Ok(())
}

/// Original header capability predicates. Numerical owners still admit actual
/// CPU capability before entering their instruction leaves.
pub fn native_experts_available() -> bool {
    true
}
pub fn kq_supported(kind: Kind) -> bool {
    matches!(kind, Kind::Q4K | Kind::Q5One | Kind::Q8Zero)
}
pub fn iq_supported(kind: Kind) -> bool {
    matches!(kind.original_id(), 16 | 17 | 18 | 21 | 22)
}
pub fn cpu_avx2_ok() -> bool {
    super::super::rust_simd::avx2_ok()
}
pub fn cpu_avx512_ok() -> bool {
    super::super::rust_simd::avx512_ok()
}

/// Admission of the explicit KQ gate/up row API (shapes, activations, CPU).
fn admit_kq_gu(
    f: &NativeFormat,
    blob: &[u8],
    act: &[&NativeActivation],
    out: &[&mut [f32]],
    (r0, r1): (usize, usize),
) -> Result<()> {
    f.validate()?;
    if !kq_supported(f.gu) {
        return Err(Error::Shape);
    }
    check_gu(f, blob, act.len(), out, (r0, r1))?;
    for a in act {
        a.check(f.gu, f.n_embd)?;
    }
    if !super::super::rust_simd::avx2_ok() {
        return Err(Error::Unsupported);
    }
    Ok(())
}
/// SiLU(gate, up) of gate/up row `r` for the chunk's tokens, stored to `out[base + t][r]`.
///
/// # Safety
/// avx2_ok(); `f.validate()` pinned the geometry and `blob.len() == f.bytes`.
unsafe fn kq_gu_row(
    f: &NativeFormat,
    blob: &[u8],
    act: &[&NativeActivation],
    (base, r): (usize, usize),
    out: &mut [&mut [f32]],
) {
    unsafe {
        let mut g = [0.0; 8];
        let mut u = g;
        for (role, values) in [(0, &mut g), (f.up_offset, &mut u)] {
            let row = &blob[role + r * f.gu_row..role + (r + 1) * f.gu_row];
            kq_dot(f.gu, row, act, f.n_embd, &mut values[..act.len()]);
        }
        for t in 0..act.len() {
            out[base + t][r] = super::super::rust_simd::silu(g[t], u[t]);
        }
    }
}
/// Original explicit KQ gate/up entry, independent of STRATA_KQ256.
pub fn kq_gu_rows(
    f: &NativeFormat,
    blob: &[u8],
    act: &[&NativeActivation],
    out: &mut [&mut [f32]],
    rows: std::ops::Range<usize>,
) -> Result<()> {
    let (r0, r1) = (rows.start, rows.end);
    admit_kq_gu(f, blob, act, out, (r0, r1))?;
    for base in (0..act.len()).step_by(8) {
        let act = &act[base..(base + 8).min(act.len())];
        for r in r0..r1 {
            // SAFETY: module header; avx2_ok() checked in admit_kq_gu; f.validate() pinned the geometry and
            // blob.len()==f.bytes.
            unsafe { kq_gu_row(f, blob, act, (base, r), out) };
        }
    }
    Ok(())
}

/// Argument shapes of the Q2 row API: width within `H`, one to eight activations, one output each, `r0 <= r1`.
fn check_q2_args(width: usize, act: usize, out: usize, (r0, r1): (usize, usize)) -> Result<()> {
    if width == 0 || width > super::super::H || act == 0 || act > 8 || act != out || r0 > r1 {
        return Err(Error::Shape);
    }
    Ok(())
}
/// Shape and CPU admission of the Q2 row API; returns the row stride.
fn check_q2_rows(
    weights: &[u8],
    width: usize,
    act: &[&super::super::rust_legacy::PlanarActivation],
    out: &[&mut [f32]],
    (r0, r1): (usize, usize),
) -> Result<usize> {
    check_q2_args(width, act.len(), out.len(), (r0, r1))?;
    let stride = Kind::Q2Zero.row_bytes(width)?;
    if weights.len() % stride != 0
        || r1 > weights.len() / stride
        || out.iter().any(|o| o.len() != weights.len() / stride)
        || act.iter().any(|a| a.0.nchunks != (width / 32) as i32)
    {
        return Err(Error::Shape);
    }
    if !super::super::rust_simd::avx2_ok() || super::super::rust_simd::avx512_ok() && !super::super::rust_simd::dq_ok()
    {
        return Err(Error::Unsupported);
    }
    Ok(stride)
}
/// Original q2_rows_any dispatch on a genuine initialized Planar activation.
pub fn q2_rows(
    weights: &[u8],
    width: usize,
    act: &[&super::super::rust_legacy::PlanarActivation],
    out: &mut [&mut [f32]],
    rows: std::ops::Range<usize>,
) -> Result<()> {
    let (r0, r1) = (rows.start, rows.end);
    let stride = check_q2_rows(weights, width, act, out, (r0, r1))?;
    let empty = super::super::rust_types::ActQ::default();
    let mut a = [&empty; 8];
    for t in 0..act.len() {
        a[t] = &act[t].0;
    }
    // SAFETY: avx2_ok() (+dq_ok() if avx512_ok()) checked above; rows are `stride = width/64*18 <= 720` bytes (width
    // <= H) and act.len() <= 8 (see rust_q2 bounds).
    unsafe { q2_dot_rows(weights, stride, &a[..act.len()], (r0, r1), out) };
    Ok(())
}
/// Q2 dot of rows `r0..r1` against the activations `a`, stored to `out[token][r]`.
///
/// # Safety
/// As `q2_rows`: the CPU gates passed, `stride <= 720`, `a.len() <= 8`.
unsafe fn q2_dot_rows(
    weights: &[u8],
    stride: usize,
    a: &[&super::super::rust_types::ActQ],
    (r0, r1): (usize, usize),
    out: &mut [&mut [f32]],
) {
    unsafe {
        let mut values = [0.0; 8];
        for r in r0..r1 {
            let row = &weights[r * stride..(r + 1) * stride];
            if super::super::rust_simd::avx512_ok() {
                super::super::rust_q2::dot512(row, a, &mut values[..a.len()]);
            } else {
                super::super::rust_q2::dot256(row, a, &mut values[..a.len()]);
            }
            for t in 0..a.len() {
                out[t][r] = values[t];
            }
        }
    }
}
