#!/usr/bin/env bash
# Build the sm120 decode probe in WSL (never on the server) and collect the PTX it compares.
#   tools/decode-sm120/build.sh [OUTDIR]     default OUTDIR=$HOME/sm120-bin
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
out="${1:-$HOME/sm120-bin}"
nvcc="${NVCC:-$HOME/cuda-toolkits/13.2.2/bin/nvcc}"
mkdir -p "$out/ptx"
"$nvcc" -O2 -std=c++17 "$here/sm120_probe.cpp" -lcuda -o "$out/sm120_probe"
for f in mtp_original_full_attention original_verify_window_moe_experts mtp_original_full_head_iq chain_window sm120_attn_daily sm120_gu_swiglu sm120_down_sub16; do
  cp "$root/crates/cuda-driver/src/$f.ptx" "$out/ptx/$f.ptx"
done
sha256sum "$out"/sm120_probe "$out"/ptx/* > "$out/SHA256SUMS"
ls -la "$out" "$out/ptx"
