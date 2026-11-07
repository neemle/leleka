//! Request admission of the native row entries: shape predicates and CPU capability gates.

#[allow(unused_imports)]
use super::*;

/// True when `n_act` activations (1..=i32::MAX) pair with `n_out` outputs and `r0..r1` is an ordered row range.
pub(super) fn batch_shaped(n_act: usize, n_out: usize, r0: usize, r1: usize) -> bool {
    n_act != 0 && n_act <= i32::MAX as usize && n_act == n_out && r0 <= r1
}
/// True when the blob is whole rows of `stride` bytes, `r1` is inside them and every output holds one cell per row.
pub(super) fn rows_fit(blob_len: usize, stride: usize, r1: usize, out: &[&mut [f32]]) -> bool {
    blob_len % stride == 0 && r1 <= blob_len / stride && out.iter().all(|o| o.len() == blob_len / stride)
}
/// True when a gate/up request matches the validated format `f`: blob size, batch, rows and `n_ff` cells per output.
pub(super) fn gu_shaped(f: &NativeFormat, blob: &[u8], n_act: usize, out: &[&mut [f32]], r0: usize, r1: usize) -> bool {
    blob.len() == f.bytes
        && batch_shaped(n_act, out.len(), r0, r1)
        && r1 <= f.n_ff
        && out.iter().all(|v| v.len() == f.n_ff)
}
/// True when a down request matches the validated format `f`: blob size, batch, rows and `n_embd` cells per output.
pub(super) fn down_shaped(
    f: &NativeFormat,
    blob: &[u8],
    n_act: usize,
    out: &[&mut [f32]],
    r0: usize,
    r1: usize,
) -> bool {
    blob.len() == f.bytes
        && batch_shaped(n_act, out.len(), r0, r1)
        && r1 <= f.n_embd
        && out.iter().all(|v| v.len() == f.n_embd)
}
/// True when a Q2_0 request has a width within H, at most eight activations and an ordered row range.
pub(super) fn q2_shaped(width: usize, n_act: usize, n_out: usize, r0: usize, r1: usize) -> bool {
    width != 0 && width <= super::super::H && n_act != 0 && n_act <= 8 && n_act == n_out && r0 <= r1
}
/// Every activation was quantized for `kind` at width `n`.
pub(super) fn admit_activations<const BYTES: usize>(
    act: &[&NativeActivation<BYTES>],
    kind: Kind,
    n: usize,
) -> Result<()> {
    for a in act {
        a.check(kind, n)?;
    }
    Ok(())
}
/// The AVX2 gate of every native row entry.
pub(super) fn require_avx2() -> Result<()> {
    if !super::super::rust_simd::avx2_ok() {
        return Err(Error::Unsupported);
    }
    Ok(())
}
/// The gate of the explicit IQ entries: AVX2, and for the 512-bit kernels AVX-512 with DQ.
pub(super) fn require_iq_cpu(avx512: bool) -> Result<()> {
    let lacks_512 = || !super::super::rust_simd::avx512_ok() || !super::super::rust_simd::dq_ok();
    if !super::super::rust_simd::avx2_ok() || avx512 && lacks_512() {
        return Err(Error::Unsupported);
    }
    Ok(())
}
/// The gate of the Q2_0 entry: AVX2, and DQ when the CPU runs the AVX-512 tree.
pub(super) fn require_q2_cpu() -> Result<()> {
    if !super::super::rust_simd::avx2_ok() || super::super::rust_simd::avx512_ok() && !super::super::rust_simd::dq_ok()
    {
        return Err(Error::Unsupported);
    }
    Ok(())
}
/// True when the dispatch would pick the 512-bit IQ gate/up kernel for this batch on a CPU without DQ.
pub(super) fn iq512_lacks_dq(kind: Kind, n_act: usize, d: &super::super::rust_simd::Dispatch) -> bool {
    d.iq512
        && (n_act as i32) >= d.mt_min
        && matches!(kind.original_id(), 16 | 17 | 18 | 21 | 22)
        && !super::super::rust_simd::dq_ok()
}
