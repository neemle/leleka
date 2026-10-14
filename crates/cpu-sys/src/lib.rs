//! Checked Rust wrappers over the C kernels in `csrc/`.
//!
//! This crate is the only place in the CPU runtime that contains `unsafe`. Its wrappers are safe
//! functions: they validate lengths and, for SIMD levels, the CPU and OS support at call time, so
//! a caller cannot reach an illegal instruction or an out-of-bounds read. See `csrc/leleka_cpu.h`
//! for the numeric contract (activations must stay in `[-127, 127]`).
//!
//! The kernels are adapted from Colibri `c/idot.h` (Apache-2.0, see `NOTICE.colibri`).

use std::fmt;

pub mod mapping;
pub mod topology;

/// ABI version this crate was written against; compared with the C library at run time.
pub const ABI_VERSION: u32 = 2;
/// Longest vector the int32 accumulators can hold exactly (`131072 * 128 * 127 < 2^31`).
pub const MAX_DOT_LEN: usize = 131_072;
/// Elements per MXFP4 or Q8_0 block.
pub const BLOCK_ELEMS: usize = 32;
/// Bytes per MXFP4 block: one E8M0 scale byte and 16 bytes of packed nibbles (ggml layout).
pub const MXFP4_BLOCK_BYTES: usize = 17;
/// Bytes per Q8_0 block: a little-endian IEEE half scale and 32 int8 values (ggml layout).
pub const Q8_0_BLOCK_BYTES: usize = 34;

mod ffi {
    unsafe extern "C" {
        pub fn leleka_cpu_abi_version() -> u32;
        pub fn leleka_dot_mxfp4_q8_0_scalar(x: *const u8, y: *const u8, nb: usize) -> f32;
        pub fn leleka_mxfp4_q8_0_isums_scalar(x: *const u8, y: *const u8, nb: usize, out: *mut i32);
        pub fn leleka_dot_mxfp4_q8r_scalar(
            x: *const u8,
            ys: *const f32,
            yq: *const i8,
            nb: usize,
        ) -> f32;
        #[cfg(all(target_arch = "x86_64", leleka_avxvnni))]
        pub fn leleka_dot_mxfp4_q8r4_avxvnni(
            x: *const u8,
            ys: *const f32,
            yq: *const i8,
            nb: usize,
        ) -> f32;
        #[cfg(target_arch = "x86_64")]
        pub fn leleka_dot_mxfp4_q8_0_avx2(x: *const u8, y: *const u8, nb: usize) -> f32;
        #[cfg(target_arch = "x86_64")]
        pub fn leleka_mxfp4_q8_0_isums_avx2(x: *const u8, y: *const u8, nb: usize, out: *mut i32);
        pub fn leleka_quantize_q8_0_scalar(x: *const f32, y: *mut u8, nb: usize);
        pub fn leleka_dot_q8_0_q8_0_scalar(x: *const u8, y: *const u8, nb: usize) -> f32;
        pub fn leleka_q8_0_q8_0_isums_scalar(x: *const u8, y: *const u8, nb: usize, out: *mut i32);
        pub fn leleka_f32_to_f16_scalar(f: f32) -> u16;
        #[cfg(target_arch = "x86_64")]
        pub fn leleka_quantize_q8_0_avx2(x: *const f32, y: *mut u8, nb: usize);
        #[cfg(target_arch = "x86_64")]
        pub fn leleka_dot_q8_0_q8_0_avx2(x: *const u8, y: *const u8, nb: usize) -> f32;
        #[cfg(target_arch = "x86_64")]
        pub fn leleka_q8_0_q8_0_isums_avx2(x: *const u8, y: *const u8, nb: usize, out: *mut i32);
        #[cfg(target_arch = "x86_64")]
        pub fn leleka_f32_to_f16_f16c(f: f32) -> u16;
        #[cfg(all(target_arch = "x86_64", leleka_avxvnni))]
        pub fn leleka_dot_q8_0_q8_0_avxvnni(x: *const u8, y: *const u8, nb: usize) -> f32;
        #[cfg(all(target_arch = "x86_64", leleka_avxvnni))]
        pub fn leleka_q8_0_q8_0_isums_avxvnni(x: *const u8, y: *const u8, nb: usize, out: *mut i32);
        #[cfg(target_arch = "x86_64")]
        pub fn leleka_dot_mxfp4_q8r_avx2(
            x: *const u8,
            ys: *const f32,
            yq: *const i8,
            nb: usize,
        ) -> f32;
        #[cfg(target_arch = "x86_64")]
        pub fn leleka_dot_mxfp4_q8r4_avx2(
            x: *const u8,
            ys: *const f32,
            yq: *const i8,
            nb: usize,
        ) -> f32;
        #[cfg(all(target_arch = "x86_64", leleka_avxvnni))]
        pub fn leleka_dot_mxfp4_q8_0_avxvnni(x: *const u8, y: *const u8, nb: usize) -> f32;
        #[cfg(all(target_arch = "x86_64", leleka_avxvnni))]
        pub fn leleka_mxfp4_q8_0_isums_avxvnni(
            x: *const u8,
            y: *const u8,
            nb: usize,
            out: *mut i32,
        );
        pub fn leleka_dot_i8i8_scalar(w: *const i8, x: *const i8, n: usize) -> i32;
        pub fn leleka_dot_i4i8_scalar(w4: *const u8, x: *const i8, n: usize) -> i32;
        #[cfg(target_arch = "x86_64")]
        pub fn leleka_dot_i8i8_avx2(w: *const i8, x: *const i8, n: usize) -> i32;
        #[cfg(target_arch = "x86_64")]
        pub fn leleka_dot_i4i8_avx2(w4: *const u8, x: *const i8, n: usize) -> i32;
        #[cfg(all(target_arch = "x86_64", leleka_avxvnni))]
        pub fn leleka_dot_i8i8_avxvnni(w: *const i8, x: *const i8, n: usize) -> i32;
        #[cfg(all(target_arch = "x86_64", leleka_avxvnni))]
        pub fn leleka_dot_i4i8_avxvnni(w4: *const u8, x: *const i8, n: usize) -> i32;
    }
}

/// Why a kernel call was refused. Nothing is computed when an error is returned.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum KernelError {
    /// Operand lengths do not match (int8 weights and activations, or packed int4 byte count).
    LengthMismatch,
    /// More than [`MAX_DOT_LEN`] elements.
    TooLong,
    /// The CPU or OS lacks the instruction set, or this build did not compile it.
    Unsupported,
}

impl fmt::Display for KernelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::LengthMismatch => "operand lengths do not match",
            Self::TooLong => "vector longer than the exact int32 accumulation limit",
            Self::Unsupported => "instruction set not available on this CPU or build",
        })
    }
}

impl std::error::Error for KernelError {}

/// The version reported by the linked C library.
pub fn abi_version() -> u32 {
    // SAFETY: takes no arguments and reads nothing.
    unsafe { ffi::leleka_cpu_abi_version() }
}

fn check_i8(w: &[i8], x: &[i8]) -> Result<(), KernelError> {
    if w.len() != x.len() {
        return Err(KernelError::LengthMismatch);
    }
    if x.len() > MAX_DOT_LEN {
        return Err(KernelError::TooLong);
    }
    Ok(())
}

fn check_i4(w4: &[u8], x: &[i8]) -> Result<(), KernelError> {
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

/// `true` when the AVX2 level can run: AVX2, FMA and F16C (Haswell and later), with the OS
/// register-state support, as the standard library determines them.
#[cfg(target_arch = "x86_64")]
pub fn avx2_available() -> bool {
    std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
        && std::arch::is_x86_feature_detected!("f16c")
}

/// `true` when the AVX-VNNI level (VEX encoded) can run and this build compiled its kernels.
#[cfg(target_arch = "x86_64")]
pub fn avxvnni_available() -> bool {
    cfg!(leleka_avxvnni) && avx2_available() && std::arch::is_x86_feature_detected!("avxvnni")
}

fn check_mx(x: &[u8], y: &[u8]) -> Result<usize, KernelError> {
    if !x.len().is_multiple_of(MXFP4_BLOCK_BYTES) || !y.len().is_multiple_of(Q8_0_BLOCK_BYTES) {
        return Err(KernelError::LengthMismatch);
    }
    let blocks = x.len() / MXFP4_BLOCK_BYTES;
    if blocks != y.len() / Q8_0_BLOCK_BYTES {
        return Err(KernelError::LengthMismatch);
    }
    Ok(blocks)
}

fn check_mx_out(blocks: usize, out: &[i32]) -> Result<(), KernelError> {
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

fn check_q8r(x: &[u8], ys: &[f32], yq: &[i8]) -> Result<usize, KernelError> {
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

fn check_q8(x: &[u8], y: &[u8]) -> Result<usize, KernelError> {
    if !x.len().is_multiple_of(Q8_0_BLOCK_BYTES) || x.len() != y.len() {
        return Err(KernelError::LengthMismatch);
    }
    Ok(x.len() / Q8_0_BLOCK_BYTES)
}

fn check_quantize(x: &[f32], out: &[u8]) -> Result<usize, KernelError> {
    if !x.len().is_multiple_of(BLOCK_ELEMS) || out.len() != x.len() / BLOCK_ELEMS * Q8_0_BLOCK_BYTES
    {
        return Err(KernelError::LengthMismatch);
    }
    Ok(x.len() / BLOCK_ELEMS)
}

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

/// Test-only access to the pinned ggml reference code (MIT, vendored in the control plane).
/// Present only with the `ggml-oracle` feature; the runtime never enables it.
#[cfg(feature = "ggml-oracle")]
pub mod oracle {
    use super::{BLOCK_ELEMS, MXFP4_BLOCK_BYTES, Q8_0_BLOCK_BYTES};

    mod ffi {
        unsafe extern "C" {
            pub fn leleka_oracle_mxfp4_block_bytes() -> u32;
            pub fn leleka_oracle_q8_0_block_bytes() -> u32;
            pub fn leleka_oracle_dequantize_mxfp4(blocks: *const u8, out: *mut f32, k: i64);
            pub fn leleka_oracle_quantize_mxfp4(x: *const f32, blocks: *mut u8, k: i64);
            pub fn leleka_oracle_dequantize_q8_0(blocks: *const u8, out: *mut f32, k: i64);
            pub fn leleka_oracle_quantize_q8_0(x: *const f32, blocks: *mut u8, k: i64);
        }
    }

    /// Block geometry as the pinned ggml compiled it: `(mxfp4_bytes, q8_0_bytes)`.
    pub fn block_bytes() -> (usize, usize) {
        // SAFETY: take no arguments and read nothing.
        unsafe {
            (
                ffi::leleka_oracle_mxfp4_block_bytes() as usize,
                ffi::leleka_oracle_q8_0_block_bytes() as usize,
            )
        }
    }

    /// Copy to storage aligned for ggml's structs (they hold half words).
    fn aligned(bytes: &[u8]) -> Vec<u64> {
        let mut words = vec![0u64; bytes.len().div_ceil(8)];
        for (i, chunk) in bytes.chunks(8).enumerate() {
            let mut word = [0u8; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            words[i] = u64::from_le_bytes(word);
        }
        words
    }

    fn unaligned(words: &[u64], len: usize) -> Vec<u8> {
        let mut bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        bytes.truncate(len);
        bytes
    }

    /// ggml's `dequantize_row_mxfp4` over whole blocks.
    pub fn dequantize_mxfp4(blocks: &[u8]) -> Vec<f32> {
        assert_eq!(blocks.len() % MXFP4_BLOCK_BYTES, 0);
        let n = blocks.len() / MXFP4_BLOCK_BYTES * BLOCK_ELEMS;
        let words = aligned(blocks);
        let mut out = vec![0f32; n];
        // SAFETY: `words` holds all source bytes with 8-byte alignment; `out` has `n` elements.
        unsafe {
            ffi::leleka_oracle_dequantize_mxfp4(words.as_ptr().cast(), out.as_mut_ptr(), n as i64)
        };
        out
    }

    /// ggml's `quantize_row_mxfp4_ref` of `x.len()` floats (a multiple of 32).
    pub fn quantize_mxfp4(x: &[f32]) -> Vec<u8> {
        assert_eq!(x.len() % BLOCK_ELEMS, 0);
        let len = x.len() / BLOCK_ELEMS * MXFP4_BLOCK_BYTES;
        let mut words = vec![0u64; len.div_ceil(8)];
        // SAFETY: `words` has at least `len` writable bytes; `x` has `x.len()` floats.
        unsafe {
            ffi::leleka_oracle_quantize_mxfp4(x.as_ptr(), words.as_mut_ptr().cast(), x.len() as i64)
        };
        unaligned(&words, len)
    }

    /// ggml's `dequantize_row_q8_0` over whole blocks.
    pub fn dequantize_q8_0(blocks: &[u8]) -> Vec<f32> {
        assert_eq!(blocks.len() % Q8_0_BLOCK_BYTES, 0);
        let n = blocks.len() / Q8_0_BLOCK_BYTES * BLOCK_ELEMS;
        let words = aligned(blocks);
        let mut out = vec![0f32; n];
        // SAFETY: `words` holds all source bytes with 8-byte alignment; `out` has `n` elements.
        unsafe {
            ffi::leleka_oracle_dequantize_q8_0(words.as_ptr().cast(), out.as_mut_ptr(), n as i64)
        };
        out
    }

    /// ggml's `quantize_row_q8_0_ref` of `x.len()` floats (a multiple of 32).
    pub fn quantize_q8_0(x: &[f32]) -> Vec<u8> {
        assert_eq!(x.len() % BLOCK_ELEMS, 0);
        let len = x.len() / BLOCK_ELEMS * Q8_0_BLOCK_BYTES;
        let mut words = vec![0u64; len.div_ceil(8)];
        // SAFETY: `words` has at least `len` writable bytes; `x` has `x.len()` floats.
        unsafe {
            ffi::leleka_oracle_quantize_q8_0(x.as_ptr(), words.as_mut_ptr().cast(), x.len() as i64)
        };
        unaligned(&words, len)
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linked_library_matches_the_declared_abi_version() {
        assert_eq!(abi_version(), ABI_VERSION);
    }

    #[test]
    fn scalar_matches_a_hand_computed_value() {
        assert_eq!(dot_i8i8_scalar(&[1, -2, 3], &[4, 5, -6]), Ok(4 - 10 - 18));
        // nibbles 0x0..0xF in byte pairs: values (n - 8): byte 0x10 -> low 0 => -8, high 1 => -7
        assert_eq!(dot_i4i8_scalar(&[0x10], &[1, 1]), Ok(-8 - 7));
        // odd length reads only the low nibble of the last byte
        assert_eq!(dot_i4i8_scalar(&[0xF8], &[2]), Ok(0));
    }

    #[test]
    fn length_and_size_errors_are_refused_before_any_read() {
        assert_eq!(
            dot_i8i8_scalar(&[1], &[1, 2]),
            Err(KernelError::LengthMismatch)
        );
        assert_eq!(
            dot_i4i8_scalar(&[0, 0], &[1, 2, 3, 4, 5]),
            Err(KernelError::LengthMismatch)
        );
        let big = vec![0i8; MAX_DOT_LEN + 1];
        assert_eq!(dot_i8i8_scalar(&big, &big), Err(KernelError::TooLong));
    }
}
