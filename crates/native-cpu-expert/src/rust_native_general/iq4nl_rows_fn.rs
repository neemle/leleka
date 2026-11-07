//! IQ4_NL, KQ gate/up and Q2_0 row entries, and the Original header capability predicates.

#[allow(unused_imports)]
use super::*;

pub fn iq4nl_rows(
    weights: &[u8],
    width: usize,
    act: &[&NativeActivation],
    out: &mut [&mut [f32]],
    r0: usize,
    r1: usize,
) -> Result<()> {
    if width == 0 || !batch_shaped(act.len(), out.len(), r0, r1) {
        return Err(Error::Shape);
    }
    let stride = Kind::Iq4Nl.row_bytes(width)?;
    if !rows_fit(weights.len(), stride, r1, out) {
        return Err(Error::Shape);
    }
    admit_activations(act, Kind::Iq4Nl, width)?;
    require_avx2()?;
    // SAFETY: module header; avx2_ok() checked above; width % 32 == 0 via row_bytes().
    unsafe {
        fill_iq4nl_rows(weights, (width, stride), act, out, (r0, r1));
    }
    Ok(())
}
/// Rows `r0..r1` of IQ4_NL against every activation, eight activations at a time, into `out`.
///
/// # Safety
/// avx2_ok() holds, every activation was checked for (IQ4_NL, `width`), `weights` holds whole rows of `stride` bytes.
unsafe fn fill_iq4nl_rows(
    weights: &[u8],
    (width, stride): (usize, usize),
    act: &[&NativeActivation],
    out: &mut [&mut [f32]],
    (r0, r1): (usize, usize),
) {
    unsafe {
        for base in (0..act.len()).step_by(8) {
            let act = &act[base..(base + 8).min(act.len())];
            let a = typed_blocks_of::<Q8Zero, 4096>(act, width / 32);
            for r in r0..r1 {
                let mut v = [0.0; 8];
                let row = &weights[r * stride..(r + 1) * stride];
                super::super::rust_iq::iq4nl(row, &a[..act.len()], &mut v[..act.len()], false);
                store_column(out, base, r, &v[..act.len()]);
            }
        }
    }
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

/// Original explicit KQ gate/up entry, independent of STRATA_KQ256.
pub fn kq_gu_rows(
    f: &NativeFormat,
    blob: &[u8],
    act: &[&NativeActivation],
    out: &mut [&mut [f32]],
    r0: usize,
    r1: usize,
) -> Result<()> {
    f.validate()?;
    if !kq_supported(f.gu) || !gu_shaped(f, blob, act.len(), out, r0, r1) {
        return Err(Error::Shape);
    }
    admit_activations(act, f.gu, f.n_embd)?;
    require_avx2()?;
    // SAFETY: module header; avx2_ok() checked above; f.validate() pinned the geometry and blob.len()==f.bytes.
    unsafe {
        fill_kq_gu_rows(f, blob, act, out, (r0, r1));
    }
    Ok(())
}
/// Rows `r0..r1` of the KQ gate/up pair, `silu(gate) * up`, against every activation, eight at a time, into `out`.
///
/// # Safety
/// avx2_ok() holds, every activation was checked for (`f.gu`, `f.n_embd`), `f` is validated and `blob` matches it.
unsafe fn fill_kq_gu_rows(
    f: &NativeFormat,
    blob: &[u8],
    act: &[&NativeActivation],
    out: &mut [&mut [f32]],
    (r0, r1): (usize, usize),
) {
    unsafe {
        for base in (0..act.len()).step_by(8) {
            let act = &act[base..(base + 8).min(act.len())];
            let raw = raw_views(act);
            for r in r0..r1 {
                let (mut g, mut u) = ([0.0; 8], [0.0; 8]);
                dot_kq(f.gu, gate_bytes(f, blob, r), f.n_embd, &raw[..act.len()], &mut g[..act.len()]);
                dot_kq(f.gu, up_bytes(f, blob, r), f.n_embd, &raw[..act.len()], &mut u[..act.len()]);
                store_silu_column(out, base, r, &g[..act.len()], &u[..act.len()]);
            }
        }
    }
}

/// Original q2_rows_any dispatch on a genuine initialized Planar activation.
pub fn q2_rows(
    weights: &[u8],
    width: usize,
    act: &[&super::super::rust_legacy::PlanarActivation],
    out: &mut [&mut [f32]],
    r0: usize,
    r1: usize,
) -> Result<()> {
    if !q2_shaped(width, act.len(), out.len(), r0, r1) {
        return Err(Error::Shape);
    }
    let stride = Kind::Q2Zero.row_bytes(width)?;
    if !rows_fit(weights.len(), stride, r1, out) || act.iter().any(|a| a.0.nchunks != (width / 32) as i32) {
        return Err(Error::Shape);
    }
    require_q2_cpu()?;
    // SAFETY: avx2_ok() (+dq_ok() if avx512_ok()) checked above; rows are `stride = width/64*18 <= 720` bytes
    // (width <= H) and act.len() <= 8 (see rust_q2 bounds).
    unsafe {
        fill_q2_rows(weights, stride, act, out, (r0, r1));
    }
    Ok(())
}
/// Rows `r0..r1` of Q2_0 against up to eight Planar activations, into `out`.
///
/// # Safety
/// avx2_ok() (and dq_ok() when avx512_ok()) holds, `weights` holds whole rows of `stride` bytes (at most 720), and
/// `act.len() <= 8`.
unsafe fn fill_q2_rows(
    weights: &[u8],
    stride: usize,
    act: &[&super::super::rust_legacy::PlanarActivation],
    out: &mut [&mut [f32]],
    (r0, r1): (usize, usize),
) {
    unsafe {
        let empty = super::super::rust_types::ActQ::default();
        let mut a = [&empty; 8];
        for t in 0..act.len() {
            a[t] = &act[t].0;
        }
        let mut values = [0.0; 8];
        for r in r0..r1 {
            let row = &weights[r * stride..(r + 1) * stride];
            if super::super::rust_simd::avx512_ok() {
                super::super::rust_q2::dot512(row, &a[..act.len()], &mut values[..act.len()]);
            } else {
                super::super::rust_q2::dot256(row, &a[..act.len()], &mut values[..act.len()]);
            }
            store_column(out, 0, r, &values[..act.len()]);
        }
    }
}
