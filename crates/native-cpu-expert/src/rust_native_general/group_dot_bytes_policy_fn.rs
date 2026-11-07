//! Moved out of the parent module by STRA-338: fn group_dot_bytes_policy, fn kq_rows, fn iq_rows, fn iq_gu_rows.

#[allow(unused_imports)]
use super::*;

pub(super) unsafe fn group_dot_bytes_policy(
    kind: Kind,
    row: &[u8],
    n: usize,
    act: &[&[u8]],
    out: &mut [f32],
    d: &super::super::rust_simd::Dispatch,
    gu: bool,
    policy_nt: usize,
) {
    unsafe {
        let nt = act.len();
        let k = kind.original_id();
        static KQ: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let kq = *KQ
            .get_or_init(|| std::env::var("STRATA_KQ256").ok().is_some_and(|s| super::super::rust_simd::atoi(&s) != 0));
        if kq && policy_nt >= 2 && ((gu && k == 12) || (!gu && matches!(k, 7 | 8))) {
            if k == 12 {
                let mut a = [&[][..]; 8];
                for t in 0..nt {
                    a[t] = std::slice::from_raw_parts(act[t].as_ptr().cast::<Q8K>(), n / 256);
                }
                super::super::rust_kq::q4_k_dot(row, &a[..nt], out);
            } else if k == 7 {
                let mut a: [&[Q8One]; 8] = [&[]; 8];
                for t in 0..nt {
                    a[t] = std::slice::from_raw_parts(act[t].as_ptr().cast(), n / 32);
                }
                super::super::rust_kq::q5_one_dot(row, &a[..nt], out);
            } else {
                let mut a: [&[Q8Zero]; 8] = [&[]; 8];
                for t in 0..nt {
                    a[t] = std::slice::from_raw_parts(act[t].as_ptr().cast(), n / 32);
                }
                super::super::rust_kq::q8_zero_dot(row, &a[..nt], out);
            }
            return;
        }
        if gu && let Some(wide) = gu_multi_route(k, policy_nt as i32, d) {
            let mut a: [&[Q8K]; 8] = [&[]; 8];
            for t in 0..nt {
                a[t] = std::slice::from_raw_parts(act[t].as_ptr().cast(), n / 256);
            }
            if wide {
                super::super::rust_iq::dot_multi512(k, row, &a[..nt], out);
            } else {
                super::super::rust_iq::dot_multi256(k, row, &a[..nt], out);
            }
            return;
        }
        if !gu && (policy_nt as i32) >= d.mt_min && k == 20 && d.iq4nl {
            let mut a: [&[Q8Zero]; 8] = [&[]; 8];
            for t in 0..nt {
                a[t] = std::slice::from_raw_parts(act[t].as_ptr().cast(), n / 32);
            }
            super::super::rust_iq::iq4nl(row, &a[..nt], out, false);
            return;
        }
        for t in 0..nt {
            out[t] = super::super::rust_ggml::dot_raw(kind, row, n, act[t]);
        }
    }
}
/// The explicit Original kq256 benchmark API is independent of its env policy.
pub fn kq_rows(
    kind: Kind,
    weights: &[u8],
    width: usize,
    act: &[&NativeActivation],
    out: &mut [&mut [f32]],
    r0: usize,
    r1: usize,
) -> Result<()> {
    if !matches!(kind, Kind::Q4K | Kind::Q5One | Kind::Q8Zero)
        || act.is_empty()
        || act.len() > i32::MAX as usize
        || act.len() != out.len()
        || r0 > r1
    {
        return Err(Error::Shape);
    }
    let stride = kind.row_bytes(width)?;
    if stride == 0
        || weights.len() % stride != 0
        || r1 > weights.len() / stride
        || out.iter().any(|o| o.len() != weights.len() / stride)
    {
        return Err(Error::Shape);
    }
    for a in act {
        a.check(kind, width)?;
    }
    if !super::super::rust_simd::avx2_ok() {
        return Err(Error::Unsupported);
    } /* SAFETY: module header; avx2_ok() checked above, check(kind,width) pinned every activation, row extents are r*stride slices. */
    unsafe {
        for base in (0..act.len()).step_by(8) {
            let act = &act[base..(base + 8).min(act.len())];
            for r in r0..r1 {
                let row = &weights[r * stride..(r + 1) * stride];
                let mut v = [0.0; 8];
                match kind {
                    Kind::Q4K => {
                        let mut a: [&[Q8K]; 8] = [&[]; 8];
                        for t in 0..act.len() {
                            a[t] = std::slice::from_raw_parts(act[t].raw().as_ptr().cast(), width / 256);
                        }
                        super::super::rust_kq::q4_k_dot(row, &a[..act.len()], &mut v[..act.len()]);
                    }
                    Kind::Q5One => {
                        let mut a: [&[Q8One]; 8] = [&[]; 8];
                        for t in 0..act.len() {
                            a[t] = std::slice::from_raw_parts(act[t].raw().as_ptr().cast(), width / 32);
                        }
                        super::super::rust_kq::q5_one_dot(row, &a[..act.len()], &mut v[..act.len()]);
                    }
                    Kind::Q8Zero => {
                        let mut a: [&[Q8Zero]; 8] = [&[]; 8];
                        for t in 0..act.len() {
                            a[t] = std::slice::from_raw_parts(act[t].raw().as_ptr().cast(), width / 32);
                        }
                        super::super::rust_kq::q8_zero_dot(row, &a[..act.len()], &mut v[..act.len()]);
                    }
                    _ => unreachable!(),
                }
                for t in 0..act.len() {
                    out[base + t][r] = v[t];
                }
            }
        }
    }
    Ok(())
}

/// Explicit Original IQ256/IQ512 benchmark entry, independent of MT/env policy.
pub fn iq_rows(
    kind: Kind,
    weights: &[u8],
    width: usize,
    act: &[&NativeActivation],
    out: &mut [&mut [f32]],
    r0: usize,
    r1: usize,
    avx512: bool,
) -> Result<()> {
    if !matches!(kind.original_id(), 16 | 17 | 18 | 21 | 22)
        || width == 0
        || act.is_empty()
        || act.len() > i32::MAX as usize
        || act.len() != out.len()
        || r0 > r1
    {
        return Err(Error::Shape);
    }
    let stride = kind.row_bytes(width)?;
    if weights.len() % stride != 0
        || r1 > weights.len() / stride
        || out.iter().any(|v| v.len() != weights.len() / stride)
    {
        return Err(Error::Shape);
    }
    for a in act {
        a.check(kind, width)?;
    }
    if !super::super::rust_simd::avx2_ok()
        || avx512 && (!super::super::rust_simd::avx512_ok() || !super::super::rust_simd::dq_ok())
    {
        return Err(Error::Unsupported);
    }
    /* SAFETY: module header; avx2_ok() (and avx512_ok()+dq_ok() when `avx512`) checked above; width % 256 == 0 via row_bytes(). */
    unsafe {
        for base in (0..act.len()).step_by(8) {
            let act = &act[base..(base + 8).min(act.len())];
            let mut a: [&[Q8K]; 8] = [&[]; 8];
            for t in 0..act.len() {
                a[t] = std::slice::from_raw_parts(act[t].raw().as_ptr().cast(), width / 256);
            }
            for r in r0..r1 {
                let row = &weights[r * stride..(r + 1) * stride];
                let mut v = [0.0; 8];
                if avx512 {
                    super::super::rust_iq::dot_multi512(kind.original_id(), row, &a[..act.len()], &mut v[..act.len()]);
                } else {
                    super::super::rust_iq::dot_multi256(kind.original_id(), row, &a[..act.len()], &mut v[..act.len()]);
                }
                for t in 0..act.len() {
                    out[base + t][r] = v[t];
                }
            }
        }
    }
    Ok(())
}
pub fn iq_gu_rows(
    f: &NativeFormat,
    blob: &[u8],
    act: &[&NativeActivation],
    out: &mut [&mut [f32]],
    r0: usize,
    r1: usize,
    avx512: bool,
) -> Result<()> {
    f.validate()?;
    if !matches!(f.gu.original_id(), 16 | 17 | 18 | 21 | 22)
        || blob.len() != f.bytes
        || act.is_empty()
        || act.len() > i32::MAX as usize
        || act.len() != out.len()
        || r0 > r1
        || r1 > f.n_ff
        || out.iter().any(|v| v.len() != f.n_ff)
    {
        return Err(Error::Shape);
    }
    for a in act {
        a.check(f.gu, f.n_embd)?;
    }
    if !super::super::rust_simd::avx2_ok()
        || avx512 && (!super::super::rust_simd::avx512_ok() || !super::super::rust_simd::dq_ok())
    {
        return Err(Error::Unsupported);
    }
    /* SAFETY: module header; gates checked above; f.validate() pinned n_embd % 256 == 0 for these kinds. */
    unsafe {
        for base in (0..act.len()).step_by(8) {
            let act = &act[base..(base + 8).min(act.len())];
            let mut a: [&[Q8K]; 8] = [&[]; 8];
            for t in 0..act.len() {
                a[t] = std::slice::from_raw_parts(act[t].raw().as_ptr().cast(), f.n_embd / 256);
            }
            for r in r0..r1 {
                let g = &blob[r * f.gu_row..(r + 1) * f.gu_row];
                let u = &blob[f.up_offset + r * f.gu_row..f.up_offset + (r + 1) * f.gu_row];
                let mut gv = [0.0; 8];
                let mut uv = gv;
                if avx512 {
                    super::super::rust_iq::dot_multi512(f.gu.original_id(), g, &a[..act.len()], &mut gv[..act.len()]);
                    super::super::rust_iq::dot_multi512(f.gu.original_id(), u, &a[..act.len()], &mut uv[..act.len()]);
                } else {
                    super::super::rust_iq::dot_multi256(f.gu.original_id(), g, &a[..act.len()], &mut gv[..act.len()]);
                    super::super::rust_iq::dot_multi256(f.gu.original_id(), u, &a[..act.len()], &mut uv[..act.len()]);
                }
                for t in 0..act.len() {
                    out[base + t][r] = super::super::rust_simd::silu(gv[t], uv[t]);
                }
            }
        }
    }
    Ok(())
}
