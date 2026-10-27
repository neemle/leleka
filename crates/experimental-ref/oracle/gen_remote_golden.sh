#!/bin/sh
# Regenerates tests/fixtures/remote_golden.json from the Original's remote_experts.cpp: the expert selection of
# `open`, the grouping of `begin`, the RemoteMeta packing and `finish`'s scatter are extracted VERBATIM (awk) and
# compiled on the host against recorder stand-ins for the cache / layout. No CUDA involved.
#   crates/experimental-ref/oracle/gen_remote_golden.sh
set -eu
here=$(cd "$(dirname "$0")" && pwd)
strata="$here/../../../engine/strata"
src="$strata/src/core/remote_experts.cpp"
out="$here/../tests/fixtures"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
# open(): rank filter ... "no unclaimed experts" check
awk '/^    std::vector<std::pair<int32_t, int32_t>> selected;$/ {on=1} on {print} on && /selected\.empty\(\)/ {exit}' "$src" > "$work/f_select.inc"
# open(): device bytes of the chosen slots
awk '/^    uint64_t needed = 0;$/ {on=1} on {print; n++} on && n==3 {exit}' "$src" > "$work/f_needed.inc"
# open(): claim bookkeeping
awk '{ if (hold != "" && index($0, "layers_present_[(size_t) pair.first] = 1;")) { print hold; on=1 } hold=$0 } on {print} on && /^    }$/ {exit}' "$src" > "$work/f_mark.inc"
# begin(): window guard ... group/start/dst/tok construction
awk '/^    if \(n <= 0 \|\| n > CAP/ {on=1} on {print} on && /^    start_\.push_back\(\(int32_t\) dst_\.size\(\)\);$/ {exit}' "$src" > "$work/f_begin.inc"
# begin(): metadata packing
awk '/auto\* meta = \(RemoteMeta\*\) h_meta_;/ {on=1} on {print} on && /meta->count = / {exit}' "$src" > "$work/f_meta.inc"
# finish(): scatter
awk '/^    for \(size_t i = 0; i < original_row_\.size\(\); \+\+i\)$/ {on=1} on {print; n++} on && n==2 {exit}' "$src" > "$work/f_finish.inc"
# struct RemoteMeta
awk '/^struct RemoteMeta \{/ {on=1} on {print} on && /^};/ {exit}' "$src" > "$work/f_struct.inc"
for f in select needed mark begin meta finish struct; do test -s "$work/f_$f.inc" || { echo "empty fragment $f" >&2; exit 1; }; done
${CXX:-clang++} -std=c++17 -O1 -ffp-contract=off -I"$work" "$here/gen_remote_golden.cpp" -o "$work/gen_remote"
mkdir -p "$out"
"$work/gen_remote" > "$out/remote_golden.json"
echo "wrote $out/remote_golden.json"
