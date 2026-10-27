#!/bin/bash
# usage: build_shim_driver.sh driver.cpp out_binary kernel.cu [kernel2.cu ...]
# The driver includes the transformed kernels with  #include SHIM_KERNEL_0  /  SHIM_KERNEL_1 ...
set -e
here=$(cd "$(dirname "$0")" && pwd)
driver=$1; out=$2; shift 2
defs=(); i=0; tmpdir=$(mktemp -d -t shimbuild)
for k in "$@"; do
  "$here/shim_transform.sh" "$k" "$tmpdir/k$i.cpp"
  defs+=("-DSHIM_KERNEL_$i=\"$tmpdir/k$i.cpp\"")
  i=$((i+1))
done
clang++ -std=c++17 -O1 ${SHIM_CXXFLAGS:-} -ffp-contract=off -Wno-unknown-pragmas -I"$here/shim" -include "$here/shim/cuda_host_shim.h" "${defs[@]}" "$driver" -o "$out"
rm -rf "$tmpdir"
