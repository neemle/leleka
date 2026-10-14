#!/bin/sh
# Runs the REAL kar_decode_levels.cu (not a port of it) on the CPU: every CUDA
# thread becomes an OS thread, __syncthreads a barrier, atomicOr an atomic. The
# case file is produced by the Rust kernel model (leleka-model-format
# kar_kernel_model, itself tested against the CPU oracle), so a pass means the
# .cu source and the model agree bit for bit on valid windows, non-finite
# inputs, corrupted launch parameters (status 1, no write), multiply status/
# reduction order and SwiGLU (tolerance 2e-6). It proves the source logic, not
# nvcc code generation or device behaviour. ASAN=1 adds AddressSanitizer
# (heap-exact buffers catch any out-of-bounds read/write; much slower).
set -eu
here=$(cd "$(dirname "$0")" && pwd)
out=${OUT:-${TMPDIR:-/tmp}/kar-emulation}
mkdir -p "$out"
cargo run --release -q -p leleka-model-format --example kar_cases -- "$out/cases.bin"
flags="-std=c++20 -O2 -ffp-contract=off -I$here/shim -include $here/shim/cuda_shim.h"
[ "${ASAN:-0}" = 1 ] && flags="$flags -g -fsanitize=address"
clang++ $flags -o "$out/harness" "$here/main.cpp"
"$out/harness" "$out/cases.bin"
