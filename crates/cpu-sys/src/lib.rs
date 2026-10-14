//! Checked Rust wrappers over the C kernels in `csrc/`.
//!
//! This crate is the only place in the CPU runtime that contains `unsafe`. Its wrappers are safe
//! functions: they validate lengths and, for SIMD levels, the CPU and OS support at call time, so
//! a caller cannot reach an illegal instruction or an out-of-bounds read. See `csrc/leleka_cpu.h`
//! for the numeric contract (activations must stay in `[-127, 127]`).
//!
//! The kernels are adapted from Colibri `c/idot.h` (Apache-2.0, see `NOTICE.colibri`).

use std::fmt;

/// ABI version this crate was written against; compared with the C library at run time.
pub const ABI_VERSION: u32 = 1;
/// Longest vector the int32 accumulators can hold exactly (`131072 * 128 * 127 < 2^31`).
pub const MAX_DOT_LEN: usize = 131_072;

mod ffi {
    unsafe extern "C" {
        pub fn leleka_cpu_abi_version() -> u32;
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

/// `true` when AVX2 can run: CPU feature and OS register-state support, as the standard library
/// determines them.
#[cfg(target_arch = "x86_64")]
pub fn avx2_available() -> bool {
    std::arch::is_x86_feature_detected!("avx2")
}

/// `true` when AVX-VNNI (VEX encoded) can run and this build compiled its kernels.
#[cfg(target_arch = "x86_64")]
pub fn avxvnni_available() -> bool {
    cfg!(leleka_avxvnni)
        && std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("avxvnni")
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
