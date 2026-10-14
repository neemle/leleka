#!/bin/sh
# usage: shim_transform.sh in.cu out.cpp   - the mechanical rewrites that let a ported .cu compile as host C++
sed -e 's/void mma16816(/void mma16816_orig_unused(/' \
    -e 's/mma16816(/shim_mma16816(/g' \
    -e 's/void cp_async16(/void cp_async16_orig_unused(/' \
    -e 's/ cp_async16(&/ shim_cp_async16(\&/g' \
    -e 's/void shim_mma16816_orig_unused(/void mma16816_orig_unused(/' \
    -e 's/asm volatile(/SHIM_ASM(/' \
    -e 's/extern __shared__ __align__(16) unsigned char smem_raw\[\];/unsigned char* smem_raw = shim_dynamic_smem();/' \
    -e 's/extern "C" __global__/extern "C"/' "$1" > "$2"
