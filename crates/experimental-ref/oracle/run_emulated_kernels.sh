#!/bin/sh
# Executes the kernel text of crates/cuda-driver/src/experimental_*.cu on the CPU (thread emulation, no GPU, no
# nvcc) and writes tests/fixtures/emulated_kernels.json for tests/emulated_kernels.rs.
#   crates/experimental-ref/oracle/run_emulated_kernels.sh [output.json]
# -ffp-contract=off pins the host float evaluation to separate IEEE operations; explicit fmaf calls in the kernels
# stay fused. nvcc's own contraction of `a * b + c` is NOT modelled (see Contraction in src/q4_0.rs).
set -eu
here=$(cd "$(dirname "$0")" && pwd)
src="$here/../../cuda-driver/src"
out=${1:-"$here/../tests/fixtures/emulated_kernels.json"}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
CXX=${CXX:-clang++}
flags="-std=c++20 -O1 -ffp-contract=off -pthread -Wno-unused-function -Wno-unknown-pragmas -Wno-unused-variable -I$here/emu"
objs=""
for f in kv_q4 kv_q8 kv_stream keyless qsa_attn cvec; do
  $CXX $flags -x c++ -include "$here/emu/cuda_runtime.h" -c "$src/experimental_$f.cu" -o "$work/$f.o"
  objs="$objs $work/$f.o"
done
$CXX $flags -I"$here" -c "$here/emulate_kernels.cpp" -o "$work/harness.o"
$CXX $flags -pthread $objs "$work/harness.o" -o "$work/emulate"
"$work/emulate" "$out"
echo "wrote $out"
