//! The C kernels in `csrc/` behind checked wrappers. Test-only (feature `c-reference`): the runtime
//! uses the Rust kernels in `simd`; this module is the independent C implementation they are
//! compared against, bit for bit, in `tests/rust_vs_c.rs`.

use crate::{
    BLOCK_ELEMS, KernelError, MAX_DOT_LEN, MXFP4_BLOCK_BYTES, Q8_0_BLOCK_BYTES, avx2_available,
};

/// ABI version this module was written against; compared with the C library at run time.
pub const ABI_VERSION: u32 = 2;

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

mod abi_version;
#[allow(unused_imports)]
pub use abi_version::abi_version;
#[cfg(target_arch = "x86_64")]
#[allow(unused_imports)]
pub use abi_version::avxvnni_available;
#[allow(unused_imports)]
use abi_version::check_i4;
#[allow(unused_imports)]
use abi_version::check_i8;
#[allow(unused_imports)]
use abi_version::check_mx;
#[allow(unused_imports)]
use abi_version::check_mx_out;
#[allow(unused_imports)]
use abi_version::check_q8;
#[allow(unused_imports)]
use abi_version::check_q8r;
#[allow(unused_imports)]
use abi_version::check_quantize;
#[allow(unused_imports)]
pub use abi_version::dot_i4i8_scalar;
#[allow(unused_imports)]
pub use abi_version::dot_i8i8_scalar;
#[cfg(target_arch = "x86_64")]
#[allow(unused_imports)]
pub use abi_version::dot_mxfp4_q8_0_avx2;
#[cfg(target_arch = "x86_64")]
#[allow(unused_imports)]
pub use abi_version::dot_mxfp4_q8_0_avxvnni;
#[allow(unused_imports)]
pub use abi_version::dot_mxfp4_q8_0_scalar;
#[cfg(target_arch = "x86_64")]
#[allow(unused_imports)]
pub use abi_version::dot_mxfp4_q8r_avx2;
#[allow(unused_imports)]
pub use abi_version::dot_mxfp4_q8r_scalar;
#[cfg(target_arch = "x86_64")]
#[allow(unused_imports)]
pub use abi_version::dot_mxfp4_q8r4_avx2;
#[cfg(target_arch = "x86_64")]
#[allow(unused_imports)]
pub use abi_version::dot_mxfp4_q8r4_avxvnni;
#[cfg(target_arch = "x86_64")]
#[allow(unused_imports)]
pub use abi_version::mxfp4_q8_0_isums_avx2;
#[cfg(target_arch = "x86_64")]
#[allow(unused_imports)]
pub use abi_version::mxfp4_q8_0_isums_avxvnni;
#[allow(unused_imports)]
pub use abi_version::mxfp4_q8_0_isums_scalar;
mod quantize_q8_0_scalar;
#[cfg(target_arch = "x86_64")]
#[allow(unused_imports)]
pub use quantize_q8_0_scalar::dot_i4i8_avx2;
#[cfg(target_arch = "x86_64")]
#[allow(unused_imports)]
pub use quantize_q8_0_scalar::dot_i4i8_avxvnni;
#[cfg(target_arch = "x86_64")]
#[allow(unused_imports)]
pub use quantize_q8_0_scalar::dot_i8i8_avx2;
#[cfg(target_arch = "x86_64")]
#[allow(unused_imports)]
pub use quantize_q8_0_scalar::dot_i8i8_avxvnni;
#[cfg(target_arch = "x86_64")]
#[allow(unused_imports)]
pub use quantize_q8_0_scalar::dot_q8_0_q8_0_avx2;
#[cfg(target_arch = "x86_64")]
#[allow(unused_imports)]
pub use quantize_q8_0_scalar::dot_q8_0_q8_0_avxvnni;
#[allow(unused_imports)]
pub use quantize_q8_0_scalar::dot_q8_0_q8_0_scalar;
#[cfg(target_arch = "x86_64")]
#[allow(unused_imports)]
pub use quantize_q8_0_scalar::f32_to_f16_bits_f16c;
#[allow(unused_imports)]
pub use quantize_q8_0_scalar::f32_to_f16_bits_scalar;
#[cfg(target_arch = "x86_64")]
#[allow(unused_imports)]
pub use quantize_q8_0_scalar::q8_0_q8_0_isums_avx2;
#[cfg(target_arch = "x86_64")]
#[allow(unused_imports)]
pub use quantize_q8_0_scalar::q8_0_q8_0_isums_avxvnni;
#[allow(unused_imports)]
pub use quantize_q8_0_scalar::q8_0_q8_0_isums_scalar;
#[cfg(target_arch = "x86_64")]
#[allow(unused_imports)]
pub use quantize_q8_0_scalar::quantize_q8_0_avx2;
#[allow(unused_imports)]
pub use quantize_q8_0_scalar::quantize_q8_0_scalar;
