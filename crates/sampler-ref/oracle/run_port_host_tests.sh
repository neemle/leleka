#!/bin/sh
# Run the pure-host tests of the Rust source-port that cannot build natively on macOS (leleka-cuda-driver and
# leleka-runtime need the Linux cfg set): a throw-away crate #[path]-includes
#   crates/cuda-driver/src/original_sampler_params.rs        (SamplerParams ABI/clamps vs the Original struct)
#   crates/engine-qwen35-cuda/src/qwen_forward/original_sampler.rs (penalty_rows / coupled counter helpers)
#   crates/engine-qwen35-cuda/src/qwen_forward/step_sampler.rs   (per-request host sampler)
#   crates/engine-qwen35-cuda/src/qwen_forward/original_sampled_serve.rs (sampled mode-17 serve glue)
# and runs their unit tests against tests/fixtures/sampler_oracle.json. On Linux the same tests run in the real crates.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
# Git Bash on Windows: the paths written into the generated Cargo.toml must be C:/... (cargo.exe does not read /c/...)
if command -v cygpath >/dev/null 2>&1; then root=$(cygpath -m "$root"); fi
work=${TMPDIR:-/tmp}/leleka_port_host_tests.$$
mkdir -p "$work/src"
cat > "$work/Cargo.toml" <<TOML
[package]
name = "shim"
version = "0.0.0"
edition = "2024"
[dependencies]
leleka-sampler-ref = { path = "$root/crates/sampler-ref" }
[dev-dependencies]
serde_json = "1"
[workspace]
TOML
cat > "$work/src/lib.rs" <<RS
#![allow(dead_code)]
extern crate self as leleka_cuda_driver;
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Error { InvalidQwenShape }
pub type Result<T> = std::result::Result<T, Error>;
#[path = "$root/crates/cuda-driver/src/original_sampler_params.rs"]
mod original_sampler_params;
pub use original_sampler_params::SamplerParams;
pub mod qwen_forward {
    pub mod contract {
        #[derive(Clone, Copy, Debug, Eq, PartialEq)]
        pub enum Error { InvalidToken, InvalidDimension, IdentityMismatch, Overflow, InputAllocation, InvalidPosition }
        pub type Result<T> = std::result::Result<T, Error>;
    }
    #[path = "$root/crates/engine-qwen35-cuda/src/qwen_forward/original_sampler.rs"]
    pub mod original_sampler;
    #[path = "$root/crates/engine-qwen35-cuda/src/qwen_forward/step_sampler.rs"]
    pub mod step_sampler;
    #[path = "$root/crates/engine-qwen35-cuda/src/qwen_forward/original_sampled_serve.rs"]
    pub mod original_sampled_serve;
}
RS
# resolve with the workspace's locked versions: offline, only those are sure to be in the cargo cache
cp "$root/Cargo.lock" "$work/Cargo.lock"
# the repo's rust-toolchain.toml pins the compiler; honour it from outside the repo
toolchain=$(sed -n 's/^channel *= *"\(.*\)"/\1/p' "$root/rust-toolchain.toml")
RUSTUP_TOOLCHAIN=${RUSTUP_TOOLCHAIN:-$toolchain} cargo test --offline --manifest-path "$work/Cargo.toml" --target-dir "${CARGO_TARGET_DIR:-$work/target}"
status=$?
rm -rf "$work"
exit $status
