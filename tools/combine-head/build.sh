#!/usr/bin/env bash
# Build the combine / head-mix probe in WSL (never on the server GPU queue by its author) and collect the PTX it compares.
#   tools/combine-head/build.sh [OUTDIR]     default OUTDIR=$HOME/combine-head-bin ; then: OUTDIR/combine_head_probe OUTDIR/ptx
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
out="${1:-$HOME/combine-head-bin}"
nvcc="${NVCC:-$HOME/cuda-toolkits/13.2.2/bin/nvcc}"
mkdir -p "$out/ptx"
"$nvcc" -O2 -std=c++17 "$here/combine_head_probe.cpp" -lcuda -o "$out/combine_head_probe"
for f in mtp_original_full_combine sm120_combine_vec4 mtp_original_full_gr_norm mtp_original_full_gr_post mtp_original_full_bf16 mtp_original_full_fused_gr chain_window; do
  cp "$root/crates/cuda-driver/src/$f.ptx" "$out/ptx/$f.ptx"
done
sha256sum "$out"/combine_head_probe "$out"/ptx/* > "$out/SHA256SUMS"
ls -la "$out" "$out/ptx"