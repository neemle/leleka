//! The portable scalar reference kernels.

use super::{
    KernelError, MXFP4_BLOCK_BYTES, Q8_0_BLOCK_BYTES, Q8rRef, check_i4, check_i8, check_multi, check_mx, check_mx_out,
    check_q8, check_q8r, check_quantize, simd,
};

// ---------------------------------------------------------------------- portable level ----------

/// Exact `sum(w[i] * x[i])`, portable reference (accepts every int8 value).
pub fn dot_i8i8_scalar(w: &[i8], x: &[i8]) -> Result<i32, KernelError> {
    check_i8(w, x)?;
    Ok(simd::dot_i8i8_scalar(w, x))
}

/// Exact dot of packed int4 weights (`value = nibble - 8`) with int8 activations, reference.
/// `w4` must hold `ceil(x.len() / 2)` bytes; element `2k` is the low nibble of byte `k`.
pub fn dot_i4i8_scalar(w4: &[u8], x: &[i8]) -> Result<i32, KernelError> {
    check_i4(w4, x)?;
    Ok(simd::dot_i4i8_scalar(w4, x))
}

/// MXFP4 weights (`x`, 17-byte ggml blocks) times Q8_0 activations (`y`, 34-byte ggml blocks),
/// portable reference. Per-block integer sums are exact; blocks are added in order in float.
pub fn dot_mxfp4_q8_0_scalar(x: &[u8], y: &[u8]) -> Result<f32, KernelError> {
    check_mx(x, y)?;
    Ok(simd::dot_mxfp4_q8_0_scalar(x, y))
}

/// The exact integer sum of each block, portable reference (`out.len()` must equal the blocks).
pub fn mxfp4_q8_0_isums_scalar(x: &[u8], y: &[u8], out: &mut [i32]) -> Result<(), KernelError> {
    let blocks = check_mx(x, y)?;
    check_mx_out(blocks, out)?;
    simd::mxfp4_q8_0_isums_scalar(x, y, out);
    Ok(())
}

/// Portable reference for the "q8r" activation layout (f32 scales, contiguous int8 quants).
pub fn dot_mxfp4_q8r_scalar(x: &[u8], ys: &[f32], yq: &[i8]) -> Result<f32, KernelError> {
    check_q8r(x, ys, yq)?;
    Ok(simd::dot_mxfp4_q8r_scalar(x, ys, yq))
}

/// Quantize floats (a multiple of 32) to Q8_0 blocks; scale = amax / 127 as a half, quants rounded
/// to nearest even and clamped to `[-127, 127]`. Non-finite input gives unspecified (but memory safe)
/// output. Portable reference for the SIMD quantizer.
pub fn quantize_q8_0_scalar(x: &[f32], out: &mut [u8]) -> Result<(), KernelError> {
    check_quantize(x, out)?;
    simd::quantize_q8_0_scalar(x, out);
    Ok(())
}

/// Q8_0 weights (`x`) times Q8_0 activations (`y`), portable reference.
pub fn dot_q8_0_q8_0_scalar(x: &[u8], y: &[u8]) -> Result<f32, KernelError> {
    check_q8(x, y)?;
    Ok(simd::dot_q8_0_q8_0_scalar(x, y))
}

/// One MXFP4 row against 1 to [`MULTI_MAX`] "q8r" activations, portable: `out[a]` equals
/// [`dot_mxfp4_q8r_scalar`] for `acts[a]` bit for bit.
pub fn dot_mxfp4_q8r_multi_scalar(x: &[u8], acts: &[Q8rRef], out: &mut [f32]) -> Result<(), KernelError> {
    check_multi(x, acts, out, MXFP4_BLOCK_BYTES)?;
    simd::dot_mxfp4_q8r_multi_scalar(x, acts, out);
    Ok(())
}

/// One Q8_0 row against 1 to [`MULTI_MAX`] "q8r" activations, portable: `out[a]` equals
/// [`dot_q8_0_q8_0_scalar`] for the Q8_0 blocks of `acts[a]` (scales as halves) bit for bit.
pub fn dot_q8_0_q8r_multi_scalar(x: &[u8], acts: &[Q8rRef], out: &mut [f32]) -> Result<(), KernelError> {
    check_multi(x, acts, out, Q8_0_BLOCK_BYTES)?;
    simd::dot_q8_0_q8r_multi_scalar(x, acts, out);
    Ok(())
}

/// Exact per-block integer sums of a Q8_0 x Q8_0 dot, portable reference.
pub fn q8_0_q8_0_isums_scalar(x: &[u8], y: &[u8], out: &mut [i32]) -> Result<(), KernelError> {
    let blocks = check_q8(x, y)?;
    check_mx_out(blocks, out)?;
    simd::q8_0_q8_0_isums_scalar(x, y, out);
    Ok(())
}

/// Float to IEEE half bits, round to nearest even (portable implementation).
pub fn f32_to_f16_bits_scalar(value: f32) -> u16 {
    simd::f32_to_f16(value)
}
