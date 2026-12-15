#!/usr/bin/env bash
# Temporary measurement script of STRA-483: run the leleka-control-plane lib test binary many times and count the failures per test.
#   scripts/stress-control-plane-lib.sh RUNS STREAMS
# STREAMS concurrent loops of RUNS sequential suite runs each; more than one stream adds CPU contention.
set -uo pipefail
runs="${1:?runs}"
streams="${2:?streams}"
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
binary="$(cargo test --locked -p leleka-control-plane --lib --no-run --message-format=json | jq -r 'select(.executable != null and .target.kind[0] == "lib") | .executable' | tail -1)"
[[ -x "$binary" ]] || { echo "no test binary" >&2; exit 2; }
work="$(mktemp -d)"
stream() {
  local id="$1" i
  for i in $(seq 1 "$runs"); do
    if ! (cd "${repo_root}/control-plane" && timeout 600 "$binary" >"${work}/s${id}-r${i}.log" 2>&1); then
      grep -E '^test .* FAILED$' "${work}/s${id}-r${i}.log" >>"${work}/failed-tests.txt" || echo "run failed without a failed test line: s${id}-r${i}" >>"${work}/failed-tests.txt"
      cp "${work}/s${id}-r${i}.log" "${work}/keep-s${id}-r${i}.log"
    fi
    rm -f "${work}/s${id}-r${i}.log"
  done
}
start=$SECONDS
for id in $(seq 1 "$streams"); do stream "$id" & done
wait
echo "binary: $binary"
echo "streams=$streams runs_per_stream=$runs total_runs=$((streams * runs)) seconds=$((SECONDS - start))"
if [[ -s "${work}/failed-tests.txt" ]]; then sort "${work}/failed-tests.txt" | uniq -c; else echo "no failed test in any run"; fi
for kept in "${work}"/keep-*.log; do
  [[ -e "$kept" ]] || continue
  echo "== ${kept##*/}"
  grep -E 'panicked|another switch' "$kept" | head -5
done
[[ -s "${work}/failed-tests.txt" ]] && exit 1
exit 0
