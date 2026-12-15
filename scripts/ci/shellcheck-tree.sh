#!/usr/bin/env bash
set -uo pipefail

root=${1:?usage: shellcheck-tree.sh <checkout-dir> <absolute-output.json>}
out=${2:?usage: shellcheck-tree.sh <checkout-dir> <absolute-output.json>}

injection_and_unsafe_expansion=SC2086,SC2046,SC2068,SC2048,SC2035,SC2091,SC2115,SC2029,SC2087,SC2064,SC2156,SC2206,SC2207,SC2231,SC2293,SC2294

cd "$root" || exit 1
mapfile -d '' files < <(git ls-files -z '*.sh')
echo "shellcheck over ${#files[@]} files in $root"

status=0
shellcheck --severity=style --include="$injection_and_unsafe_expansion" --format=json1 "${files[@]}" > "$out" || status=$?
if [ "$status" -gt 1 ]; then
  echo "shellcheck failed with status $status" >&2
  exit "$status"
fi
shellcheck --severity=style --include="$injection_and_unsafe_expansion" --format=gcc "${files[@]}" || true
