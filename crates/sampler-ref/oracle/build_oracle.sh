#!/bin/sh
# Rebuild the host oracle and regenerate the committed fixtures. macOS or Linux, clang++ or g++, no CUDA.
#   crates/sampler-ref/oracle/build_oracle.sh [output_dir]
# -ffp-contract=off pins the host float evaluation to separate IEEE operations (no FMA), which is the
# contract the Rust reference documents. Compile flags are echoed into the fixture header.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
out=${1:-"$here/../tests/fixtures"}
bin=${TMPDIR:-/tmp}/leleka_sampler_oracle.$$
${CXX:-clang++} -std=c++17 -O1 -ffp-contract=off -fno-fast-math -Wno-unused-function -Wno-unused-variable \
  -I "$root/engine/strata/include" -I "$here/stub" "$here/gen_fixtures.cpp" -o "$bin"
mkdir -p "$out"
"$bin" "$out/sampler_oracle.json"
rm -f "$bin"
