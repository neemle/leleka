#!/bin/sh
# Syntax-check (and, with a driver .cpp, execute) a ported .cu on a host without nvcc, through shim/cuda_host_shim.h.
# usage: check_cu_syntax.sh file.cu [more.cu ...]      (only parses; asm volatile is stubbed, extern __shared__ remapped)
set -e
here=$(cd "$(dirname "$0")" && pwd)
for f in "$@"; do
  tmp=$(mktemp -t shimcu).cpp
  sed -e 's/asm volatile(/SHIM_ASM(/' \
      -e 's/extern __shared__ __align__(16) unsigned char smem_raw\[\];/unsigned char* smem_raw = shim_dynamic_smem();/' \
      -e 's/extern "C" __global__/extern "C"/' "$f" > "$tmp"
  clang++ -std=c++17 -fsyntax-only -ffp-contract=off -Wall -Wno-unused-function -Wno-unused-variable -Wno-unused-but-set-variable \
          -Wno-pass-failed -Wno-unknown-pragmas -I"$here/shim" -include "$here/shim/cuda_host_shim.h" "$tmp"
  echo "ok: $f"
  rm -f "$tmp"
done
