#!/bin/bash
# Build and run every host-executed CUDA-kernel oracle (see shim/cuda_host_shim.h for what is and is not emulated).
# Each driver prints PASS/FAIL and exits non-zero on a mismatch against its own FP64/integer reference.
# usage: run_shim_oracles.sh [name ...]      (default: all)
set -e
here=$(cd "$(dirname "$0")" && pwd)
src="$here/../src"
work=${TMPDIR:-/tmp}/leleka_shim_oracles.$$
mkdir -p "$work"
trap 'rm -rf "$work"' EXIT
failed=0
run() {   # name driver [kernel.cu ...]   (SHIM_CXXFLAGS from the environment of the caller)
  local name=$1 driver=$2; shift 2
  if [ $# -gt 0 ] && [ -n "${ONLY:-}" ] && ! echo " $ONLY " | grep -q " $name "; then return; fi
  echo "== $name"
  "$here/build_shim_driver.sh" "$here/drivers/$driver" "$work/$name" "$@"
  "$work/$name" || failed=1
}
ONLY="$*"
run qsa_prompt_attn_variants qsa_prompt_attn_variants.cpp "$src/qsa_prompt_attention_variants.cu"
SHIM_CXXFLAGS=-DTEST_V2 run qsa_prompt_attn_v2 qsa_prompt_attn_variants.cpp "$src/qsa_prompt_attention.cu"
run misc_kernels misc_kernels.cpp "$src/mmq_original_prefill_misc.cu" "$src/device_poison.cu" "$src/mmq_original_group_swiglu.cu" > /dev/null
run native_flash_attn flash_attn.cpp "$src/native_flash_attn.cu"
run s_gemv_legacy s_gemv_legacy.cpp "$src/s_gemv_legacy.cu" > /dev/null
exit $failed
