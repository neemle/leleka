//! Safe wrappers over the C reference for Q8_0: float quantizer, Q8_0 x Q8_0 dots and block sums, float to half
//! conversion, and the AVX2/AVX-VNNI int8 and int4 dots; each SIMD level is checked against its scalar twin.

use super::{KernelError, avx2_available, check_i4, check_i8, check_mx_out, check_q8, check_quantize, ffi};
#[cfg(target_arch="x86_64")]
use super::avxvnni_available;

/// Quantize floats (a multiple of 32) to Q8_0 blocks; scale = amax / 127 as a half, quants rounded
/// to nearest even and clamped to `[-127, 127]`. Non-finite input gives unspecified (but memory safe)
/// output. Portable reference for the SIMD quantizer.
pub fn quantize_q8_0_scalar(x: &[f32], out: &mut [u8]) -> Result<(), KernelError> {
    let blocks = check_quantize(x, out)?;
    // SAFETY: `x` has `blocks * 32` floats and `out` has `blocks * 34` writable bytes, checked above.
    unsafe { ffi::leleka_quantize_q8_0_scalar(x.as_ptr(), out.as_mut_ptr(), blocks) };
    Ok(())
}

/// AVX2 quantizer; bit-identical to [`quantize_q8_0_scalar`].
#[cfg(target_arch = "x86_64")]
pub fn quantize_q8_0_avx2(x: &[f32], out: &mut [u8]) -> Result<(), KernelError> {
    let blocks = check_quantize(x, out)?;
    if !avx2_available() {
        return Err(KernelError::Unsupported);
    }
    // SAFETY: sizes checked; AVX2, FMA and F16C verified just above.
    unsafe { ffi::leleka_quantize_q8_0_avx2(x.as_ptr(), out.as_mut_ptr(), blocks) };
    Ok(())
}

/// Q8_0 weights (`x`) times Q8_0 activations (`y`), portable reference.
pub fn dot_q8_0_q8_0_scalar(x: &[u8], y: &[u8]) -> Result<f32, KernelError> {
    let blocks = check_q8(x, y)?;
    // SAFETY: both slices hold `blocks` 34-byte blocks, checked above.
    Ok(unsafe { ffi::leleka_dot_q8_0_q8_0_scalar(x.as_ptr(), y.as_ptr(), blocks) })
}

/// Exact per-block integer sums of a Q8_0 x Q8_0 dot, portable reference.
pub fn q8_0_q8_0_isums_scalar(x: &[u8], y: &[u8], out: &mut [i32]) -> Result<(), KernelError> {
    let blocks = check_q8(x, y)?;
    check_mx_out(blocks, out)?;
    // SAFETY: sizes checked above; `out` has `blocks` writable elements.
    unsafe { ffi::leleka_q8_0_q8_0_isums_scalar(x.as_ptr(), y.as_ptr(), blocks, out.as_mut_ptr()) };
    Ok(())
}

/// AVX2 level of [`dot_q8_0_q8_0_scalar`]; equal within float summation order.
#[cfg(target_arch = "x86_64")]
pub fn dot_q8_0_q8_0_avx2(x: &[u8], y: &[u8]) -> Result<f32, KernelError> {
    let blocks = check_q8(x, y)?;
    if !avx2_available() {
        return Err(KernelError::Unsupported);
    }
    // SAFETY: sizes checked; AVX2, FMA and F16C verified just above.
    Ok(unsafe { ffi::leleka_dot_q8_0_q8_0_avx2(x.as_ptr(), y.as_ptr(), blocks) })
}

/// AVX2 level of [`q8_0_q8_0_isums_scalar`]; exactly equal.
#[cfg(target_arch = "x86_64")]
pub fn q8_0_q8_0_isums_avx2(x: &[u8], y: &[u8], out: &mut [i32]) -> Result<(), KernelError> {
    let blocks = check_q8(x, y)?;
    check_mx_out(blocks, out)?;
    if !avx2_available() {
        return Err(KernelError::Unsupported);
    }
    // SAFETY: sizes checked; AVX2, FMA and F16C verified just above.
    unsafe { ffi::leleka_q8_0_q8_0_isums_avx2(x.as_ptr(), y.as_ptr(), blocks, out.as_mut_ptr()) };
    Ok(())
}

/// AVX-VNNI level of [`dot_q8_0_q8_0_scalar`]; equal within float summation order.
#[cfg(target_arch = "x86_64")]
pub fn dot_q8_0_q8_0_avxvnni(x: &[u8], y: &[u8]) -> Result<f32, KernelError> {
    let blocks = check_q8(x, y)?;
    if !avxvnni_available() {
        return Err(KernelError::Unsupported);
    }
    #[cfg(leleka_avxvnni)]
    {
        // SAFETY: sizes checked; AVX2, FMA, F16C and AVX-VNNI verified just above.
        Ok(unsafe { ffi::leleka_dot_q8_0_q8_0_avxvnni(x.as_ptr(), y.as_ptr(), blocks) })
    }
    #[cfg(not(leleka_avxvnni))]
    {
        let _ = blocks;
        Err(KernelError::Unsupported)
    }
}

/// AVX-VNNI level of [`q8_0_q8_0_isums_scalar`]; exactly equal.
#[cfg(target_arch = "x86_64")]
pub fn q8_0_q8_0_isums_avxvnni(x: &[u8], y: &[u8], out: &mut [i32]) -> Result<(), KernelError> {
    let blocks = check_q8(x, y)?;
    check_mx_out(blocks, out)?;
    if !avxvnni_available() {
        return Err(KernelError::Unsupported);
    }
    #[cfg(leleka_avxvnni)]
    {
        // SAFETY: sizes checked; AVX2, FMA, F16C and AVX-VNNI verified just above.
        unsafe {
            ffi::leleka_q8_0_q8_0_isums_avxvnni(x.as_ptr(), y.as_ptr(), blocks, out.as_mut_ptr())
        };
        Ok(())
    }
    #[cfg(not(leleka_avxvnni))]
    {
        let _ = blocks;
        Err(KernelError::Unsupported)
    }
}

/// Float to IEEE half bits, round to nearest even (portable implementation).
pub fn f32_to_f16_bits_scalar(value: f32) -> u16 {
    // SAFETY: pure function of its argument.
    unsafe { ffi::leleka_f32_to_f16_scalar(value) }
}

/// Float to IEEE half bits with the F16C instruction; `None` if the CPU lacks it.
#[cfg(target_arch = "x86_64")]
pub fn f32_to_f16_bits_f16c(value: f32) -> Option<u16> {
    if !avx2_available() {
        return None;
    }
    // SAFETY: F16C verified just above.
    Some(unsafe { ffi::leleka_f32_to_f16_f16c(value) })
}

/// AVX2 version of [`dot_i8i8_scalar`]. Activations must be in `[-127, 127]` to match it.
#[cfg(target_arch = "x86_64")]
pub fn dot_i8i8_avx2(w: &[i8], x: &[i8]) -> Result<i32, KernelError> {
    check_i8(w, x)?;
    if !avx2_available() {
        return Err(KernelError::Unsupported);
    }
    // SAFETY: lengths checked; AVX2 verified just above.
    Ok(unsafe { ffi::leleka_dot_i8i8_avx2(w.as_ptr(), x.as_ptr(), x.len()) })
}

/// AVX2 version of [`dot_i4i8_scalar`]. Activations must be in `[-127, 127]` to match it.
#[cfg(target_arch = "x86_64")]
pub fn dot_i4i8_avx2(w4: &[u8], x: &[i8]) -> Result<i32, KernelError> {
    check_i4(w4, x)?;
    if !avx2_available() {
        return Err(KernelError::Unsupported);
    }
    // SAFETY: lengths checked; AVX2 verified just above.
    Ok(unsafe { ffi::leleka_dot_i4i8_avx2(w4.as_ptr(), x.as_ptr(), x.len()) })
}

/// AVX-VNNI version of [`dot_i8i8_scalar`]. Activations must be in `[-127, 127]` to match it.
#[cfg(target_arch = "x86_64")]
pub fn dot_i8i8_avxvnni(w: &[i8], x: &[i8]) -> Result<i32, KernelError> {
    check_i8(w, x)?;
    if !avxvnni_available() {
        return Err(KernelError::Unsupported);
    }
    #[cfg(leleka_avxvnni)]
    {
        // SAFETY: lengths checked; AVX2 and AVX-VNNI verified just above.
        Ok(unsafe { ffi::leleka_dot_i8i8_avxvnni(w.as_ptr(), x.as_ptr(), x.len()) })
    }
    #[cfg(not(leleka_avxvnni))]
    {
        Err(KernelError::Unsupported)
    }
}

/// AVX-VNNI version of [`dot_i4i8_scalar`]. Activations must be in `[-127, 127]` to match it.
#[cfg(target_arch = "x86_64")]
pub fn dot_i4i8_avxvnni(w4: &[u8], x: &[i8]) -> Result<i32, KernelError> {
    check_i4(w4, x)?;
    if !avxvnni_available() {
        return Err(KernelError::Unsupported);
    }
    #[cfg(leleka_avxvnni)]
    {
        // SAFETY: lengths checked; AVX2 and AVX-VNNI verified just above.
        Ok(unsafe { ffi::leleka_dot_i4i8_avxvnni(w4.as_ptr(), x.as_ptr(), x.len()) })
    }
    #[cfg(not(leleka_avxvnni))]
    {
        Err(KernelError::Unsupported)
    }
}
