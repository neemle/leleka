#!/bin/sh
# Host (macOS) test runner for `closed_kernels.rs`, the pure half of the closed driver programs for native_flash_attn,
# s_gemv_legacy and device_poison. leleka-cuda-driver only builds with the Linux cfg, so a throw-away crate #[path]-includes
# the file and the three pure modules it plans with (native_flash_attn, s_gemv_legacy, device_arena) and stands in for the
# four items it takes from `crate::experimental` (Arg, PtxPin, ExperimentalError, Result/invalid) and `crate::qwen_ffi::sha256`
# (a different, deterministic 32-byte digest: the tests only use it to compare a pin with the bytes it was computed from).
# On Linux the same tests run inside the real crate (`cargo test -p leleka-cuda-driver --features cuda-driver`).
set -eu
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
work=${TMPDIR:-/tmp}/leleka_closed_kernels_host.$$
mkdir -p "$work/src"
cat > "$work/Cargo.toml" <<TOML
[package]
name = "closed-kernels-host"
version = "0.0.0"
edition = "2024"
[dependencies]
[dev-dependencies]
serde_json = "1"
[workspace]
TOML
cat > "$work/src/lib.rs" <<RS
#![allow(dead_code)]
pub mod experimental {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Arg { Ptr, PtrOpt, I32, I64, F32 }
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct PtxPin { pub source_sha256: [u8; 32], pub ptx_sha256: [u8; 32] }
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub enum ExperimentalError { Invalid(&'static str), NotEnabled(&'static str), Unpinned(&'static str) }
    pub type Result<T> = std::result::Result<T, ExperimentalError>;
    pub fn invalid<T>(message: &'static str) -> Result<T> { Err(ExperimentalError::Invalid(message)) }
    pub const MAX_ENTRY_ARGUMENTS: usize = 24;
}
pub mod qwen_ffi {
    pub fn sha256(bytes: &[u8]) -> [u8; 32] {
        let mut out = [0u8; 32];
        for (i, b) in bytes.iter().enumerate() { out[i % 32] = out[i % 32].wrapping_mul(31).wrapping_add(*b).wrapping_add(i as u8); }
        out[31] ^= bytes.len() as u8;
        out
    }
}
#[path = "$root/crates/cuda-driver/src/native_flash_attn.rs"]
pub mod native_flash_attn;
#[path = "$root/crates/cuda-driver/src/s_gemv_legacy.rs"]
pub mod s_gemv_legacy;
#[path = "$root/crates/cuda-driver/src/device_arena.rs"]
pub mod device_arena;
#[path = "$root/crates/cuda-driver/src/closed_kernels.rs"]
pub mod closed_kernels;
RS
# closed_kernels.rs include_str!s its siblings relative to its own path
toolchain=$(sed -n 's/^channel *= *"\(.*\)"/\1/p' "$root/rust-toolchain.toml")
set +e
RUSTUP_TOOLCHAIN=${RUSTUP_TOOLCHAIN:-$toolchain} cargo test --offline --manifest-path "$work/Cargo.toml" --target-dir "${CARGO_TARGET_DIR:-$work/target}" "$@"
status=$?
rm -rf "$work"
exit $status
