//! The AVX2 and AVX-VNNI dot, quantize and multi-activation kernels (x86-64 only).

use super::{
    KernelError, MXFP4_BLOCK_BYTES, Q8_0_BLOCK_BYTES, Q8rRef, check_i4, check_i8, check_multi, check_mx, check_mx_out,
    check_q8, check_q8r, check_quantize, simd,
};
#[cfg(target_arch="x86_64")]
use super::{avx2_available, avxvnni_available};

/// AVX2 version of [`dot_i8i8_scalar`]. Activations must be in `[-127, 127]` to match it.
#[cfg(target_arch = "x86_64")]
pub fn dot_i8i8_avx2(w: &[i8], x: &[i8]) -> Result<i32, KernelError> {
    check_i8(w, x)?;
    with_avx2!(simd::x86::dot_i8i8_avx2(w, x))
}

/// AVX2 version of [`dot_i4i8_scalar`]. Activations must be in `[-127, 127]` to match it.
#[cfg(target_arch = "x86_64")]
pub fn dot_i4i8_avx2(w4: &[u8], x: &[i8]) -> Result<i32, KernelError> {
    check_i4(w4, x)?;
    with_avx2!(simd::x86::dot_i4i8_avx2(w4, x))
}

/// AVX2 level of [`dot_mxfp4_q8_0_scalar`]; equal within float summation order.
#[cfg(target_arch = "x86_64")]
pub fn dot_mxfp4_q8_0_avx2(x: &[u8], y: &[u8]) -> Result<f32, KernelError> {
    check_mx(x, y)?;
    with_avx2!(simd::x86::dot_mxfp4_q8_0_avx2(x, y))
}

/// AVX2 level of [`mxfp4_q8_0_isums_scalar`]; exactly equal.
#[cfg(target_arch = "x86_64")]
pub fn mxfp4_q8_0_isums_avx2(x: &[u8], y: &[u8], out: &mut [i32]) -> Result<(), KernelError> {
    let blocks = check_mx(x, y)?;
    check_mx_out(blocks, out)?;
    with_avx2!(simd::x86::mxfp4_q8_0_isums_avx2(x, y, out))
}

/// EXPERIMENTAL: AVX2 dot with the "q8r" activation layout (f32 scales, contiguous int8 quants).
#[cfg(target_arch = "x86_64")]
pub fn dot_mxfp4_q8r_avx2(x: &[u8], ys: &[f32], yq: &[i8]) -> Result<f32, KernelError> {
    check_q8r(x, ys, yq)?;
    with_avx2!(simd::x86::dot_mxfp4_q8r_avx2(x, ys, yq))
}

/// EXPERIMENTAL: as [`dot_mxfp4_q8r_avx2`] with four blocks and four accumulators per iteration.
#[cfg(target_arch = "x86_64")]
pub fn dot_mxfp4_q8r4_avx2(x: &[u8], ys: &[f32], yq: &[i8]) -> Result<f32, KernelError> {
    check_q8r(x, ys, yq)?;
    with_avx2!(simd::x86::dot_mxfp4_q8r4_avx2(x, ys, yq))
}

/// AVX2 quantizer; bit-identical to [`quantize_q8_0_scalar`].
#[cfg(target_arch = "x86_64")]
pub fn quantize_q8_0_avx2(x: &[f32], out: &mut [u8]) -> Result<(), KernelError> {
    check_quantize(x, out)?;
    with_avx2!(simd::x86::quantize_q8_0_avx2(x, out))
}

/// AVX2 level of [`dot_q8_0_q8_0_scalar`]; equal within float summation order.
#[cfg(target_arch = "x86_64")]
pub fn dot_q8_0_q8_0_avx2(x: &[u8], y: &[u8]) -> Result<f32, KernelError> {
    check_q8(x, y)?;
    with_avx2!(simd::x86::dot_q8_0_q8_0_avx2(x, y))
}

/// AVX2 level of [`q8_0_q8_0_isums_scalar`]; exactly equal.
#[cfg(target_arch = "x86_64")]
pub fn q8_0_q8_0_isums_avx2(x: &[u8], y: &[u8], out: &mut [i32]) -> Result<(), KernelError> {
    let blocks = check_q8(x, y)?;
    check_mx_out(blocks, out)?;
    with_avx2!(simd::x86::q8_0_q8_0_isums_avx2(x, y, out))
}

/// One MXFP4 row against 1 to [`MULTI_MAX`] activations, decoding the row once: `out[a]` equals
/// [`dot_mxfp4_q8r4_avx2`] for `acts[a]` bit for bit.
#[cfg(target_arch = "x86_64")]
pub fn dot_mxfp4_q8r4_multi_avx2(x: &[u8], acts: &[Q8rRef], out: &mut [f32]) -> Result<(), KernelError> {
    check_multi(x, acts, out, MXFP4_BLOCK_BYTES)?;
    with_avx2!(simd::x86::dot_mxfp4_q8r4_multi_avx2(x, acts, out))
}

/// One Q8_0 row against 1 to [`MULTI_MAX`] "q8r" activations: `out[a]` equals [`dot_q8_0_q8_0_avx2`]
/// for the Q8_0 blocks of `acts[a]` (scales as halves) bit for bit.
#[cfg(target_arch = "x86_64")]
pub fn dot_q8_0_q8r_multi_avx2(x: &[u8], acts: &[Q8rRef], out: &mut [f32]) -> Result<(), KernelError> {
    check_multi(x, acts, out, Q8_0_BLOCK_BYTES)?;
    with_avx2!(simd::x86::dot_q8_0_q8r_multi_avx2(x, acts, out))
}

/// Float to IEEE half bits with the F16C instruction; `None` if the CPU lacks it.
#[cfg(target_arch = "x86_64")]
pub fn f32_to_f16_bits_f16c(value: f32) -> Option<u16> {
    if !avx2_available() {
        return None;
    }
    // SAFETY: F16C verified just above.
    Some(unsafe { simd::x86::f32_to_f16_f16c(value) })
}

// ------------------------------------------------------------------------- AVX-VNNI level --------

/// AVX-VNNI version of [`dot_i8i8_scalar`]. Activations must be in `[-127, 127]` to match it.
#[cfg(target_arch = "x86_64")]
pub fn dot_i8i8_avxvnni(w: &[i8], x: &[i8]) -> Result<i32, KernelError> {
    check_i8(w, x)?;
    with_avxvnni!(simd::x86::dot_i8i8_avxvnni(w, x))
}

/// AVX-VNNI version of [`dot_i4i8_scalar`]. Activations must be in `[-127, 127]` to match it.
#[cfg(target_arch = "x86_64")]
pub fn dot_i4i8_avxvnni(w4: &[u8], x: &[i8]) -> Result<i32, KernelError> {
    check_i4(w4, x)?;
    with_avxvnni!(simd::x86::dot_i4i8_avxvnni(w4, x))
}

/// AVX-VNNI level of [`dot_mxfp4_q8_0_scalar`]; equal within float summation order.
#[cfg(target_arch = "x86_64")]
pub fn dot_mxfp4_q8_0_avxvnni(x: &[u8], y: &[u8]) -> Result<f32, KernelError> {
    check_mx(x, y)?;
    with_avxvnni!(simd::x86::dot_mxfp4_q8_0_avxvnni(x, y))
}

/// AVX-VNNI level of [`mxfp4_q8_0_isums_scalar`]; exactly equal.
#[cfg(target_arch = "x86_64")]
pub fn mxfp4_q8_0_isums_avxvnni(x: &[u8], y: &[u8], out: &mut [i32]) -> Result<(), KernelError> {
    let blocks = check_mx(x, y)?;
    check_mx_out(blocks, out)?;
    with_avxvnni!(simd::x86::mxfp4_q8_0_isums_avxvnni(x, y, out))
}

/// AVX-VNNI four-accumulator kernel for the "q8r" layout; bit-identical to [`dot_mxfp4_q8r4_avx2`].
#[cfg(target_arch = "x86_64")]
pub fn dot_mxfp4_q8r4_avxvnni(x: &[u8], ys: &[f32], yq: &[i8]) -> Result<f32, KernelError> {
    check_q8r(x, ys, yq)?;
    with_avxvnni!(simd::x86::dot_mxfp4_q8r4_avxvnni(x, ys, yq))
}

/// AVX-VNNI level of [`dot_q8_0_q8_0_scalar`]; equal within float summation order.
#[cfg(target_arch = "x86_64")]
pub fn dot_q8_0_q8_0_avxvnni(x: &[u8], y: &[u8]) -> Result<f32, KernelError> {
    check_q8(x, y)?;
    with_avxvnni!(simd::x86::dot_q8_0_q8_0_avxvnni(x, y))
}

/// AVX-VNNI level of [`q8_0_q8_0_isums_scalar`]; exactly equal.
#[cfg(target_arch = "x86_64")]
pub fn q8_0_q8_0_isums_avxvnni(x: &[u8], y: &[u8], out: &mut [i32]) -> Result<(), KernelError> {
    let blocks = check_q8(x, y)?;
    check_mx_out(blocks, out)?;
    with_avxvnni!(simd::x86::q8_0_q8_0_isums_avxvnni(x, y, out))
}

/// AVX-VNNI level of [`dot_mxfp4_q8r4_multi_avx2`]: `out[a]` equals [`dot_mxfp4_q8r4_avxvnni`] for `acts[a]`.
#[cfg(target_arch = "x86_64")]
pub fn dot_mxfp4_q8r4_multi_avxvnni(x: &[u8], acts: &[Q8rRef], out: &mut [f32]) -> Result<(), KernelError> {
    check_multi(x, acts, out, MXFP4_BLOCK_BYTES)?;
    with_avxvnni!(simd::x86::dot_mxfp4_q8r4_multi_avxvnni(x, acts, out))
}

/// AVX-VNNI level of [`dot_q8_0_q8r_multi_avx2`]: `out[a]` equals [`dot_q8_0_q8_0_avxvnni`] for the Q8_0
/// blocks of `acts[a]`.
#[cfg(target_arch = "x86_64")]
pub fn dot_q8_0_q8r_multi_avxvnni(x: &[u8], acts: &[Q8rRef], out: &mut [f32]) -> Result<(), KernelError> {
    check_multi(x, acts, out, Q8_0_BLOCK_BYTES)?;
    with_avxvnni!(simd::x86::dot_q8_0_q8r_multi_avxvnni(x, acts, out))
}
