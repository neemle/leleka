#!/usr/bin/env bash
# Build the HEAD_CHAIN_BATCH probe in WSL (never on the server) and collect the PTX it compares.
#   tools/decode-sm120/build_head_chain.sh [OUTDIR]     default OUTDIR=$HOME/sm120-head-chain-bin ; then: OUTDIR/sm120_probe_head_chain OUTDIR/ptx
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
out="${1:-$HOME/sm120-head-chain-bin}"
nvcc="${NVCC:-$HOME/cuda-toolkits/13.2.2/bin/nvcc}"
mkdir -p "$out/ptx"
"$nvcc" -O2 -std=c++17 "$here/sm120_probe_head_chain.cpp" -lcuda -o "$out/sm120_probe_head_chain"
for f in mtp_original_full_gr_post mtp_original_full_gr_norm mtp_original_full_bf16 sm120_head_chain; do
  cp "$root/crates/cuda-driver/src/$f.ptx" "$out/ptx/$f.ptx"
done
sha256sum "$out"/sm120_probe_head_chain "$out"/ptx/* > "$out/SHA256SUMS"
ls -la "$out" "$out/ptx"
