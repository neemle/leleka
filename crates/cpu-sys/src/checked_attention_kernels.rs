//! The argument-checked scalar and AVX2 entry points of the attention score and weighted-sum kernels; the elementwise
//! kernels (SwiGLU, f16 conversion, the softmax exponent sum) are the second clause of the same checked surface.

use super::{AttnShape, KernelError, ScoreSpec, check_scores, check_swiglu, check_weighted_sum, simd};
#[cfg(target_arch="x86_64")]
use super::avx2_available;

/// Attention scores for a group of `heads` query heads that share the keys:
/// `out[g * n + i] = scale * dot(q[g * hd ..][..hd], keys[i * stride ..][..hd])` with
/// `hd = q.len() / heads` (portable). `keys` must hold every position read.
pub fn attn_scores_scalar(q: &[f32], keys: &[f32], spec: ScoreSpec, out: &mut [f32]) -> Result<(), KernelError> {
    check_scores(q, keys.len(), spec.shape, out)?;
    simd::attn_scores_scalar(q, keys, spec, out);
    Ok(())
}

/// AVX2 + FMA level of [`attn_scores_scalar`]; equal within float summation order.
#[cfg(target_arch = "x86_64")]
pub fn attn_scores_avx2(q: &[f32], keys: &[f32], spec: ScoreSpec, out: &mut [f32]) -> Result<(), KernelError> {
    check_scores(q, keys.len(), spec.shape, out)?;
    with_avx2!(simd::x86::attn_scores_avx2(q, keys, spec, out))
}

/// Weighted sums of the values for a group of heads:
/// `out[g * hd ..][..hd] = sum_i weights[g * n + i] * values[i * stride ..][..hd]` with
/// `hd = out.len() / heads` (portable).
pub fn attn_weighted_sum_scalar(
    weights: &[f32],
    values: &[f32],
    shape: AttnShape,
    out: &mut [f32],
) -> Result<(), KernelError> {
    check_weighted_sum(weights, values.len(), shape, out)?;
    simd::attn_weighted_sum_scalar(weights, values, shape, out);
    Ok(())
}

/// AVX2 + FMA level of [`attn_weighted_sum_scalar`]; equal within float summation order.
#[cfg(target_arch = "x86_64")]
pub fn attn_weighted_sum_avx2(
    weights: &[f32],
    values: &[f32],
    shape: AttnShape,
    out: &mut [f32],
) -> Result<(), KernelError> {
    check_weighted_sum(weights, values.len(), shape, out)?;
    with_avx2!(simd::x86::attn_weighted_sum_avx2(weights, values, shape, out))
}

/// As [`attn_scores_scalar`] with the keys stored as IEEE half floats (bit patterns).
pub fn attn_scores_f16_scalar(q: &[f32], keys: &[u16], spec: ScoreSpec, out: &mut [f32]) -> Result<(), KernelError> {
    check_scores(q, keys.len(), spec.shape, out)?;
    simd::attn_scores_f16_scalar(q, keys, spec, out);
    Ok(())
}

/// AVX2 + FMA + F16C level of [`attn_scores_f16_scalar`]; equal within float summation order.
#[cfg(target_arch = "x86_64")]
pub fn attn_scores_f16_avx2(q: &[f32], keys: &[u16], spec: ScoreSpec, out: &mut [f32]) -> Result<(), KernelError> {
    check_scores(q, keys.len(), spec.shape, out)?;
    with_avx2!(simd::x86::attn_scores_f16_avx2(q, keys, spec, out))
}

/// As [`attn_weighted_sum_scalar`] with the values stored as IEEE half floats.
pub fn attn_weighted_sum_f16_scalar(
    weights: &[f32],
    values: &[u16],
    shape: AttnShape,
    out: &mut [f32],
) -> Result<(), KernelError> {
    check_weighted_sum(weights, values.len(), shape, out)?;
    simd::attn_weighted_sum_f16_scalar(weights, values, shape, out);
    Ok(())
}

/// AVX2 + FMA + F16C level of [`attn_weighted_sum_f16_scalar`]; equal within float summation order.
#[cfg(target_arch = "x86_64")]
pub fn attn_weighted_sum_f16_avx2(
    weights: &[f32],
    values: &[u16],
    shape: AttnShape,
    out: &mut [f32],
) -> Result<(), KernelError> {
    check_weighted_sum(weights, values.len(), shape, out)?;
    with_avx2!(simd::x86::attn_weighted_sum_f16_avx2(weights, values, shape, out))
}

/// The gpt-oss expert activation, element by element (portable):
/// `out = min(g, limit) * sigmoid(alpha * min(g, limit)) * (clamp(u, -limit, limit) + 1)`.
pub fn swiglu_oai_scalar(gate: &[f32], up: &[f32], alpha: f32, limit: f32, out: &mut [f32]) -> Result<(), KernelError> {
    check_swiglu(gate, up, out)?;
    simd::swiglu_oai_scalar(gate, up, alpha, limit, out);
    Ok(())
}

/// AVX2 + FMA level of [`swiglu_oai_scalar`] with a vector `exp` (relative error below about 1e-6).
#[cfg(target_arch = "x86_64")]
pub fn swiglu_oai_avx2(gate: &[f32], up: &[f32], alpha: f32, limit: f32, out: &mut [f32]) -> Result<(), KernelError> {
    check_swiglu(gate, up, out)?;
    with_avx2!(simd::x86::swiglu_oai_avx2(gate, up, alpha, limit, out))
}
/// Floats to IEEE half bit patterns, round to nearest even (portable). The slices must be equally long.
pub fn f32_to_f16_slice_scalar(src: &[f32], dst: &mut [u16]) -> Result<(), KernelError> {
    if src.len() != dst.len() {
        return Err(KernelError::LengthMismatch);
    }
    simd::f32_to_f16_slice_scalar(src, dst);
    Ok(())
}

/// F16C level of [`f32_to_f16_slice_scalar`]; bit-identical to it.
#[cfg(target_arch = "x86_64")]
pub fn f32_to_f16_slice_avx2(src: &[f32], dst: &mut [u16]) -> Result<(), KernelError> {
    if src.len() != dst.len() {
        return Err(KernelError::LengthMismatch);
    }
    with_avx2!(simd::x86::f32_to_f16_slice_avx2(src, dst))
}
/// IEEE half bit patterns to floats (portable). The slices must be equally long.
pub fn f16_to_f32_slice_scalar(src: &[u16], dst: &mut [f32]) -> Result<(), KernelError> {
    if src.len() != dst.len() {
        return Err(KernelError::LengthMismatch);
    }
    simd::f16_to_f32_slice_scalar(src, dst);
    Ok(())
}

/// F16C level of [`f16_to_f32_slice_scalar`]; bit-identical to it.
#[cfg(target_arch = "x86_64")]
pub fn f16_to_f32_slice_avx2(src: &[u16], dst: &mut [f32]) -> Result<(), KernelError> {
    if src.len() != dst.len() {
        return Err(KernelError::LengthMismatch);
    }
    with_avx2!(simd::x86::f16_to_f32_slice_avx2(src, dst))
}

/// Replaces each `x[i]` by `exp(x[i] - max)` and returns their sum (portable).
pub fn exp_shift_sum_scalar(x: &mut [f32], max: f32) -> Result<f32, KernelError> {
    Ok(simd::exp_shift_sum_scalar(x, max))
}

/// AVX2 + FMA level of [`exp_shift_sum_scalar`]: relative error below 3e-7 per element for arguments
/// above -87 (smaller arguments give 0).
#[cfg(target_arch = "x86_64")]
pub fn exp_shift_sum_avx2(x: &mut [f32], max: f32) -> Result<f32, KernelError> {
    with_avx2!(simd::x86::exp_shift_sum_avx2(x, max))
}
