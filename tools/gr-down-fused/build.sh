#!/usr/bin/env bash
# Build the probe of the fused hyper-connection split + down kernel (never run on a GPU by its author) and collect the PTX it loads.
#   tools/gr-down-fused/build.sh [OUTDIR]     default OUTDIR=$HOME/gr-down-fused-bin ; then: OUTDIR/gr_down_fused_probe OUTDIR/ptx
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
out="${1:-$HOME/gr-down-fused-bin}"
nvcc="${NVCC:-$HOME/cuda-toolkits/13.2.2/bin/nvcc}"
mkdir -p "$out/ptx"
"$nvcc" -O2 -std=c++17 "$here/gr_down_fused_probe.cpp" -lcuda -o "$out/gr_down_fused_probe"
for f in chain_window sm120_gr_down_fused; do
  cp "$root/crates/cuda-driver/src/$f.ptx" "$out/ptx/$f.ptx"
done
sha256sum "$out"/gr_down_fused_probe "$out"/ptx/* > "$out/SHA256SUMS"
ls -la "$out" "$out/ptx"
