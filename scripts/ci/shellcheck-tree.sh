#!/usr/bin/env bash
set -uo pipefail

root=${1:?usage: shellcheck-tree.sh <checkout-dir> <absolute-output.json>}
out=${2:?usage: shellcheck-tree.sh <checkout-dir> <absolute-output.json>}

cd "$root"
mapfile -d '' files < <(git ls-files -z '*.sh')
echo "shellcheck over ${#files[@]} files in $root"

status=0
shellcheck --severity=warning --format=json1 "${files[@]}" > "$out" || status=$?
if [ "$status" -gt 1 ]; then
  echo "shellcheck failed with status $status" >&2
  exit "$status"
fi
shellcheck --severity=warning --format=gcc "${files[@]}" || true
