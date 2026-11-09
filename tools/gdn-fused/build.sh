#!/usr/bin/env bash
# Build the GDN fused-kernel probe (never run on the server's GPU queue by its author) and collect the PTX it compares.
#   tools/gdn-fused/build.sh [OUTDIR]     default OUTDIR=$HOME/gdn-fused-bin ; then: OUTDIR/gdn_fused_probe OUTDIR/ptx
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
out="${1:-$HOME/gdn-fused-bin}"
nvcc="${NVCC:-$HOME/cuda-toolkits/13.2.2/bin/nvcc}"
mkdir -p "$out/ptx"
"$nvcc" -O2 -std=c++17 "$here/gdn_fused_probe.cpp" -lcuda -o "$out/gdn_fused_probe"
for f in original_verify sm120_gdn_fused chain_window; do
  cp "$root/crates/cuda-driver/src/$f.ptx" "$out/ptx/$f.ptx"
done
sha256sum "$out"/gdn_fused_probe "$out"/ptx/* > "$out/SHA256SUMS"
ls -la "$out" "$out/ptx"
