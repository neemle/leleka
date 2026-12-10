#!/usr/bin/env bash
# Build the probe of the fused hyper-connection split + down kernel and collect the PTX it loads.
#   tools/gr-down-fused/build.sh [OUTDIR] [SET]   default OUTDIR=$HOME/gr-down-fused-bin, SET=flash-next (or q4_lite)
#   then: OUTDIR/gr_down_fused_probe OUTDIR/ptx
# SET q4_lite builds the probe for 2048 wide rows (low rank 256) and takes the ptx-q4lite images of both modules.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
out="${1:-$HOME/gr-down-fused-bin}"
set_name="${2:-flash-next}"
nvcc="${NVCC:-$HOME/cuda-toolkits/13.2.2/bin/nvcc}"
mkdir -p "$out/ptx"
case "$set_name" in
  flash-next) widths=(); src="$root/crates/cuda-driver/src"; suffix="" ;;
  q4_lite) widths=(-DPROBE_N=2048 -DPROBE_LR=256); src="$root/crates/cuda-driver/ptx-q4lite"; suffix="_q4lite" ;;
  *) echo "unknown set $set_name" >&2; exit 2 ;;
esac
"$nvcc" -O2 -std=c++17 "${widths[@]}" "$here/gr_down_fused_probe.cpp" -lcuda -o "$out/gr_down_fused_probe"
for f in chain_window sm120_gr_down_fused; do
  cp "$src/$f$suffix.ptx" "$out/ptx/$f.ptx"
done
sha256sum "$out"/gr_down_fused_probe "$out"/ptx/* > "$out/SHA256SUMS"
ls -la "$out" "$out/ptx"
