//! Safe Rust wrappers over the C reference kernels: ABI version, int8/int4 dots, MXFP4 x Q8_0 dots and block sums,
//! and the q8r layout, at scalar, AVX2 and AVX-VNNI level, with the shared length checks that make the FFI calls sound.

use super::{BLOCK_ELEMS, KernelError, MAX_DOT_LEN, MXFP4_BLOCK_BYTES, Q8_0_BLOCK_BYTES, avx2_available, ffi};

/// The version reported by the linked C library.
pub fn abi_version() -> u32 {
    // SAFETY: takes no arguments and reads nothing.
    unsafe { ffi::leleka_cpu_abi_version() }
}

pub(super) fn check_i8(w: &[i8], x: &[i8]) -> Result<(), KernelError> {
    if w.len() != x.len() {
        return Err(KernelError::LengthMismatch);
    }
    if x.len() > MAX_DOT_LEN {
        return Err(KernelError::TooLong);
    }
    Ok(())
}

pub(super) fn check_i4(w4: &[u8], x: &[i8]) -> Result<(), KernelError> {
    if w4.len() != x.len().div_ceil(2) {
        return Err(KernelError::LengthMismatch);
    }
    if x.len() > MAX_DOT_LEN {
        return Err(KernelError::TooLong);
    }
    Ok(())
}

/// Exact `sum(w[i] * x[i])`, portable reference (accepts every int8 value).
pub fn dot_i8i8_scalar(w: &[i8], x: &[i8]) -> Result<i32, KernelError> {
    check_i8(w, x)?;
    // SAFETY: both slices have exactly `x.len()` readable elements, checked above.
    Ok(unsafe { ffi::leleka_dot_i8i8_scalar(w.as_ptr(), x.as_ptr(), x.len()) })
}

/// Exact dot of packed int4 weights (`value = nibble - 8`) with int8 activations, reference.
/// `w4` must hold `ceil(x.len() / 2)` bytes; element `2k` is the low nibble of byte `k`.
pub fn dot_i4i8_scalar(w4: &[u8], x: &[i8]) -> Result<i32, KernelError> {
    check_i4(w4, x)?;
    // SAFETY: `w4` has ceil(n/2) bytes and `x` has n elements, checked above.
    Ok(unsafe { ffi::leleka_dot_i4i8_scalar(w4.as_ptr(), x.as_ptr(), x.len()) })
}

/// `true` when the AVX-VNNI level (VEX encoded) can run and this build compiled its kernels.
#[cfg(target_arch = "x86_64")]
pub fn avxvnni_available() -> bool {
    cfg!(leleka_avxvnni) && avx2_available() && std::arch::is_x86_feature_detected!("avxvnni")
}

pub(super) fn check_mx(x: &[u8], y: &[u8]) -> Result<usize, KernelError> {
    if !x.len().is_multiple_of(MXFP4_BLOCK_BYTES) || !y.len().is_multiple_of(Q8_0_BLOCK_BYTES) {
        return Err(KernelError::LengthMismatch);
    }
    let blocks = x.len() / MXFP4_BLOCK_BYTES;
    if blocks != y.len() / Q8_0_BLOCK_BYTES {
        return Err(KernelError::LengthMismatch);
    }
    Ok(blocks)
}

pub(super) fn check_mx_out(blocks: usize, out: &[i32]) -> Result<(), KernelError> {
    if out.len() == blocks {
        Ok(())
    } else {
        Err(KernelError::LengthMismatch)
    }
}

/// MXFP4 weights (`x`, 17-byte ggml blocks) times Q8_0 activations (`y`, 34-byte ggml blocks),
/// portable reference. Per-block integer sums are exact; blocks are added in order in float.
pub fn dot_mxfp4_q8_0_scalar(x: &[u8], y: &[u8]) -> Result<f32, KernelError> {
    let blocks = check_mx(x, y)?;
    // SAFETY: x holds `blocks` 17-byte blocks and y holds `blocks` 34-byte blocks, checked above.
    Ok(unsafe { ffi::leleka_dot_mxfp4_q8_0_scalar(x.as_ptr(), y.as_ptr(), blocks) })
}

/// The exact integer sum of each block, portable reference (`out.len()` must equal the blocks).
pub fn mxfp4_q8_0_isums_scalar(x: &[u8], y: &[u8], out: &mut [i32]) -> Result<(), KernelError> {
    let blocks = check_mx(x, y)?;
    check_mx_out(blocks, out)?;
    // SAFETY: operand sizes checked above; `out` has `blocks` writable elements.
    unsafe {
        ffi::leleka_mxfp4_q8_0_isums_scalar(x.as_ptr(), y.as_ptr(), blocks, out.as_mut_ptr())
    };
    Ok(())
}

/// AVX2 level of [`dot_mxfp4_q8_0_scalar`]; equal within float summation order.
#[cfg(target_arch = "x86_64")]
pub fn dot_mxfp4_q8_0_avx2(x: &[u8], y: &[u8]) -> Result<f32, KernelError> {
    let blocks = check_mx(x, y)?;
    if !avx2_available() {
        return Err(KernelError::Unsupported);
    }
    // SAFETY: sizes checked; AVX2, FMA and F16C verified just above.
    Ok(unsafe { ffi::leleka_dot_mxfp4_q8_0_avx2(x.as_ptr(), y.as_ptr(), blocks) })
}

/// AVX2 level of [`mxfp4_q8_0_isums_scalar`]; exactly equal.
#[cfg(target_arch = "x86_64")]
pub fn mxfp4_q8_0_isums_avx2(x: &[u8], y: &[u8], out: &mut [i32]) -> Result<(), KernelError> {
    let blocks = check_mx(x, y)?;
    check_mx_out(blocks, out)?;
    if !avx2_available() {
        return Err(KernelError::Unsupported);
    }
    // SAFETY: sizes checked; AVX2, FMA and F16C verified just above.
    unsafe { ffi::leleka_mxfp4_q8_0_isums_avx2(x.as_ptr(), y.as_ptr(), blocks, out.as_mut_ptr()) };
    Ok(())
}

pub(super) fn check_q8r(x: &[u8], ys: &[f32], yq: &[i8]) -> Result<usize, KernelError> {
    let blocks = ys.len();
    if yq.len() != blocks * BLOCK_ELEMS || x.len() != blocks * MXFP4_BLOCK_BYTES {
        return Err(KernelError::LengthMismatch);
    }
    Ok(blocks)
}

/// EXPERIMENTAL: AVX2 dot with the "q8r" activation layout (f32 scales, contiguous int8 quants).
#[cfg(target_arch = "x86_64")]
pub fn dot_mxfp4_q8r_avx2(x: &[u8], ys: &[f32], yq: &[i8]) -> Result<f32, KernelError> {
    let blocks = check_q8r(x, ys, yq)?;
    if !avx2_available() {
        return Err(KernelError::Unsupported);
    }
    // SAFETY: sizes checked; AVX2, FMA and F16C verified just above.
    Ok(unsafe { ffi::leleka_dot_mxfp4_q8r_avx2(x.as_ptr(), ys.as_ptr(), yq.as_ptr(), blocks) })
}

/// EXPERIMENTAL: as [`dot_mxfp4_q8r_avx2`] with four blocks and four accumulators per iteration.
#[cfg(target_arch = "x86_64")]
pub fn dot_mxfp4_q8r4_avx2(x: &[u8], ys: &[f32], yq: &[i8]) -> Result<f32, KernelError> {
    let blocks = check_q8r(x, ys, yq)?;
    if !avx2_available() {
        return Err(KernelError::Unsupported);
    }
    // SAFETY: sizes checked; AVX2, FMA and F16C verified just above.
    Ok(unsafe { ffi::leleka_dot_mxfp4_q8r4_avx2(x.as_ptr(), ys.as_ptr(), yq.as_ptr(), blocks) })
}

/// Portable reference for the "q8r" activation layout (f32 scales, contiguous int8 quants).
pub fn dot_mxfp4_q8r_scalar(x: &[u8], ys: &[f32], yq: &[i8]) -> Result<f32, KernelError> {
    let blocks = check_q8r(x, ys, yq)?;
    // SAFETY: sizes checked above.
    Ok(unsafe { ffi::leleka_dot_mxfp4_q8r_scalar(x.as_ptr(), ys.as_ptr(), yq.as_ptr(), blocks) })
}

/// AVX-VNNI four-accumulator kernel for the "q8r" layout; bit-identical to [`dot_mxfp4_q8r4_avx2`].
#[cfg(target_arch = "x86_64")]
pub fn dot_mxfp4_q8r4_avxvnni(x: &[u8], ys: &[f32], yq: &[i8]) -> Result<f32, KernelError> {
    let blocks = check_q8r(x, ys, yq)?;
    if !avxvnni_available() {
        return Err(KernelError::Unsupported);
    }
    #[cfg(leleka_avxvnni)]
    {
        // SAFETY: sizes checked; AVX2, FMA, F16C and AVX-VNNI verified just above.
        Ok(unsafe {
            ffi::leleka_dot_mxfp4_q8r4_avxvnni(x.as_ptr(), ys.as_ptr(), yq.as_ptr(), blocks)
        })
    }
    #[cfg(not(leleka_avxvnni))]
    {
        let _ = blocks;
        Err(KernelError::Unsupported)
    }
}

/// AVX-VNNI level of [`dot_mxfp4_q8_0_scalar`]; equal within float summation order.
#[cfg(target_arch = "x86_64")]
pub fn dot_mxfp4_q8_0_avxvnni(x: &[u8], y: &[u8]) -> Result<f32, KernelError> {
    let blocks = check_mx(x, y)?;
    if !avxvnni_available() {
        return Err(KernelError::Unsupported);
    }
    #[cfg(leleka_avxvnni)]
    {
        // SAFETY: sizes checked; AVX2, FMA, F16C and AVX-VNNI verified just above.
        Ok(unsafe { ffi::leleka_dot_mxfp4_q8_0_avxvnni(x.as_ptr(), y.as_ptr(), blocks) })
    }
    #[cfg(not(leleka_avxvnni))]
    {
        let _ = blocks;
        Err(KernelError::Unsupported)
    }
}

/// AVX-VNNI level of [`mxfp4_q8_0_isums_scalar`]; exactly equal.
#[cfg(target_arch = "x86_64")]
pub fn mxfp4_q8_0_isums_avxvnni(x: &[u8], y: &[u8], out: &mut [i32]) -> Result<(), KernelError> {
    let blocks = check_mx(x, y)?;
    check_mx_out(blocks, out)?;
    if !avxvnni_available() {
        return Err(KernelError::Unsupported);
    }
    #[cfg(leleka_avxvnni)]
    {
        // SAFETY: sizes checked; AVX2, FMA, F16C and AVX-VNNI verified just above.
        unsafe {
            ffi::leleka_mxfp4_q8_0_isums_avxvnni(x.as_ptr(), y.as_ptr(), blocks, out.as_mut_ptr())
        };
        Ok(())
    }
    #[cfg(not(leleka_avxvnni))]
    {
        let _ = blocks;
        Err(KernelError::Unsupported)
    }
}

pub(super) fn check_q8(x: &[u8], y: &[u8]) -> Result<usize, KernelError> {
    if !x.len().is_multiple_of(Q8_0_BLOCK_BYTES) || x.len() != y.len() {
        return Err(KernelError::LengthMismatch);
    }
    Ok(x.len() / Q8_0_BLOCK_BYTES)
}

pub(super) fn check_quantize(x: &[f32], out: &[u8]) -> Result<usize, KernelError> {
    if !x.len().is_multiple_of(BLOCK_ELEMS) || out.len() != x.len() / BLOCK_ELEMS * Q8_0_BLOCK_BYTES
    {
        return Err(KernelError::LengthMismatch);
    }
    Ok(x.len() / BLOCK_ELEMS)
}
