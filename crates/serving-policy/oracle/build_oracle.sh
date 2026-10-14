#!/bin/sh
# Rebuild the host oracle and regenerate the committed fixture. macOS or Linux, clang++ or g++, no CUDA.
#   crates/serving-policy/oracle/build_oracle.sh [output_dir]
set -eu
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
out=${1:-"$here/../tests/fixtures"}
bin=${TMPDIR:-/tmp}/leleka_serving_oracle.$$
${CXX:-clang++} -std=c++17 -O1 -Wno-unused-function \
  -I "$root/engine/strata/include" "$here/gen_host_fixtures.cpp" -o "$bin"
mkdir -p "$out"
"$bin" "$out/host_oracle.json"
rm -f "$bin"
