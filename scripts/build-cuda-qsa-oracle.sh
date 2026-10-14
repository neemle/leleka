#!/usr/bin/env bash
# New test-only harness; never launches a GPU or rebuilds the server.
set -euo pipefail
[[ $# == 1 ]] || { echo 'Usage: build-cuda-qsa-oracle.sh PRIVATE_OUTPUT_DIRECTORY' >&2; exit 2; }
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
out="$1"
mkdir -p "$out"
nvcc --version | tee "$out/compiler.txt"
grep 'V12.8.93' "$out/compiler.txt"
(cd "$root" && sha256sum --check scripts/cuda-qsa-oracle/source.sha256)
common=(-std=c++17 -O3 -arch=sm_120 -Xcompiler=-ffunction-sections,-fdata-sections -I"$root/engine/strata/include")
for part in native rope index; do
 nvcc "${common[@]}" --use_fast_math -c "$root/scripts/cuda-qsa-oracle/oracle_$part.cu" -o "$out/$part.o"
done
for part in select attention; do
 nvcc "${common[@]}" --fmad=true --ftz=false -c "$root/scripts/cuda-qsa-oracle/oracle_$part.cu" -o "$out/$part.o"
done
nvcc "${common[@]}" --fmad=false --ftz=false "$root/scripts/cuda-qsa-oracle/main.cu" "$out/"{native,rope,index,select,attention}.o -Xlinker=--gc-sections -L/usr/local/cuda/lib64/stubs -lcuda -o "$out/qsa_oracle"
sha256sum "$out/qsa_oracle" "$out/"*.o > "$out/binary.sha256"
