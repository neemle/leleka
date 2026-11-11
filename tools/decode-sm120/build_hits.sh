#!/usr/bin/env bash
# Build the HITS_IN_COMBINE probe in WSL (never on the server) and collect the PTX it compares.
#   tools/decode-sm120/build_hits.sh [OUTDIR]     default OUTDIR=$HOME/sm120-hits-bin ; then: OUTDIR/sm120_probe_hits OUTDIR/ptx
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
out="${1:-$HOME/sm120-hits-bin}"
nvcc="${NVCC:-$HOME/cuda-toolkits/13.2.2/bin/nvcc}"
mkdir -p "$out/ptx"
"$nvcc" -O2 -std=c++17 "$here/sm120_probe_hits.cpp" -lcuda -o "$out/sm120_probe_hits"
for f in mtp_original_full_s2 mtp_original_full_combine sm120_combine_vec4 sm120_combine_hits; do
  cp "$root/crates/cuda-driver/src/$f.ptx" "$out/ptx/$f.ptx"
done
sha256sum "$out"/sm120_probe_hits "$out"/ptx/* > "$out/SHA256SUMS"
ls -la "$out" "$out/ptx"
