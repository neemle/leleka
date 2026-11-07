//! Moved out of the parent module by STRA-338: fn iq4nl_rows, fn native_experts_available, fn kq_supported, fn iq_supported, fn cpu_avx2_ok, fn cpu_avx512_ok ....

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
    if width == 0 || act.is_empty() || act.len() > i32::MAX as usize || act.len() != out.len() || r0 > r1 {
        return Err(Error::Shape);
    }
    let stride = Kind::Iq4Nl.row_bytes(width)?;
    if weights.len() % stride != 0
        || r1 > weights.len() / stride
        || out.iter().any(|v| v.len() != weights.len() / stride)
    {
        return Err(Error::Shape);
    }
    for a in act {
        a.check(Kind::Iq4Nl, width)?;
    }
    if !super::super::rust_simd::avx2_ok() {
        return Err(Error::Unsupported);
    }
    /* SAFETY: module header; avx2_ok() checked above; width % 32 == 0 via row_bytes(). */
    unsafe {
        for base in (0..act.len()).step_by(8) {
            let act = &act[base..(base + 8).min(act.len())];
            let mut a: [&[Q8Zero]; 8] = [&[]; 8];
            for t in 0..act.len() {
                a[t] = std::slice::from_raw_parts(act[t].raw().as_ptr().cast(), width / 32);
            }
            for r in r0..r1 {
                let mut v = [0.0; 8];
                super::super::rust_iq::iq4nl(
                    &weights[r * stride..(r + 1) * stride],
                    &a[..act.len()],
                    &mut v[..act.len()],
                    false,
                );
                for t in 0..act.len() {
                    out[base + t][r] = v[t];
                }
            }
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
    if !kq_supported(f.gu)
        || blob.len() != f.bytes
        || act.is_empty()
        || act.len() > i32::MAX as usize
        || act.len() != out.len()
        || r0 > r1
        || r1 > f.n_ff
        || out.iter().any(|o| o.len() != f.n_ff)
    {
        return Err(Error::Shape);
    }
    for a in act {
        a.check(f.gu, f.n_embd)?;
    }
    if !super::super::rust_simd::avx2_ok() {
        return Err(Error::Unsupported);
    }
    /* SAFETY: module header; avx2_ok() checked above; f.validate() pinned the geometry and blob.len()==f.bytes. */
    unsafe {
        for base in (0..act.len()).step_by(8) {
            let act = &act[base..(base + 8).min(act.len())];
            for r in r0..r1 {
                let mut g = [0.0; 8];
                let mut u = g;
                for (role, values) in [(0, &mut g), (f.up_offset, &mut u)] {
                    let row = &blob[role + r * f.gu_row..role + (r + 1) * f.gu_row];
                    match f.gu {
                        Kind::Q4K => {
                            let mut a: [&[Q8K]; 8] = [&[]; 8];
                            for t in 0..act.len() {
                                a[t] = std::slice::from_raw_parts(act[t].raw().as_ptr().cast(), f.n_embd / 256);
                            }
                            super::super::rust_kq::q4_k_dot(row, &a[..act.len()], &mut values[..act.len()]);
                        }
                        Kind::Q5One => {
                            let mut a: [&[Q8One]; 8] = [&[]; 8];
                            for t in 0..act.len() {
                                a[t] = std::slice::from_raw_parts(act[t].raw().as_ptr().cast(), f.n_embd / 32);
                            }
                            super::super::rust_kq::q5_one_dot(row, &a[..act.len()], &mut values[..act.len()]);
                        }
                        Kind::Q8Zero => {
                            let mut a: [&[Q8Zero]; 8] = [&[]; 8];
                            for t in 0..act.len() {
                                a[t] = std::slice::from_raw_parts(act[t].raw().as_ptr().cast(), f.n_embd / 32);
                            }
                            super::super::rust_kq::q8_zero_dot(row, &a[..act.len()], &mut values[..act.len()]);
                        }
                        _ => unreachable!(),
                    }
                }
                for t in 0..act.len() {
                    out[base + t][r] = super::super::rust_simd::silu(g[t], u[t]);
                }
            }
        }
    }
    Ok(())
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
    if width == 0 || width > super::super::H || act.is_empty() || act.len() > 8 || act.len() != out.len() || r0 > r1 {
        return Err(Error::Shape);
    }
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
    let empty = super::super::rust_types::ActQ::default();
    let mut a = [&empty; 8];
    for t in 0..act.len() {
        a[t] = &act[t].0;
    }
    let mut values = [0.0; 8]; /* SAFETY: avx2_ok() (+dq_ok() if avx512_ok()) checked above; rows are `stride = width/64*18 <= 720` bytes (width <= H) and act.len() <= 8 (see rust_q2 bounds). */
    unsafe {
        for r in r0..r1 {
            let row = &weights[r * stride..(r + 1) * stride];
            if super::super::rust_simd::avx512_ok() {
                super::super::rust_q2::dot512(row, &a[..act.len()], &mut values[..act.len()]);
            } else {
                super::super::rust_q2::dot256(row, &a[..act.len()], &mut values[..act.len()]);
            }
            for t in 0..act.len() {
                out[t][r] = values[t];
            }
        }
    }
    Ok(())
}
