#!/usr/bin/env bash
# Compiles the encoder's PTX on a host that has nvcc; no GPU is used. The PTX is committed beside the source, so a
# build of the converter needs no toolkit.
#
#   compile.sh <nvcc> <out.ptx>
set -euo pipefail

nvcc=$1
out=$2
here=$(cd "$(dirname "$0")" && pwd)

# --fmad=false and IEEE division and square root: the kernel must round as the CPU encoder does.
"$nvcc" -ptx -O3 -arch=sm_86 -std=c++17 --fmad=false --ftz=false --prec-div=true --prec-sqrt=true \
    "$here/trellis_encode.cu" -o "$out"
"$nvcc" --version | tail -n 2
sha256sum "$here/trellis_encode.cu" "$out"
