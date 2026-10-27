#!/bin/sh
# Rebuild the conversation golden fixtures from the pinned ORIGINAL C++ sources.
# Host-only: no CUDA, no model, no network. Needs clang++ or g++ with C++20.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../../../.." && pwd)
strata="$root/engine/strata"
cxx=${CXX:-c++}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
stub="$here/stub"   # minimal cuda_runtime.h so the CUDA-free state sources compile on a CUDA-less host
flags="-std=c++20 -O1 -I$strata/include -I$stub -I$strata/src/core"
$cxx $flags "$here/gen_cache_golden.cpp" "$strata/src/core/conversation_memory.cpp" -o "$tmp/gen_cache"
"$tmp/gen_cache" > "$here/cache_golden.json"
echo "wrote $here/cache_golden.json"
$cxx $flags "$here/gen_state_golden.cpp" "$strata/src/core/conversation_state.cpp" \
    "$strata/src/core/conversation_snapshot.cpp" -o "$tmp/gen_state"
"$tmp/gen_state" > "$here/state_golden.json"
echo "wrote $here/state_golden.json"
$cxx $flags "$here/gen_manager_golden.cpp" -o "$tmp/gen_manager"
"$tmp/gen_manager" > "$here/manager_golden.json"
echo "wrote $here/manager_golden.json"
