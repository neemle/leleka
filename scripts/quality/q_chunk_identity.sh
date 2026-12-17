#!/usr/bin/env bash
# STRA-435: is the shipped prefill chunk bit-identical to 2048 on current main? Teacher-forced replay of one 256k-class capture.
#
# Four runs of the SAME capture, binary and configuration, two arms per process (a second stack in one process can fail to open, so never more than two):
#
#   p1: R1a = <shape>@<base>/<base>      R1b = <shape>@<shipped>/<shipped>     the shipped chunk against the baseline
#   p2: R2a = <shape>@<shipped>/<shipped>  R2b = <shape>@<base>/<base>         the order reversed
#
# which gives every pair the acceptance criterion asks for: the shipped chunk against 2048 twice, 2048 against 2048 once and the shipped chunk
# against itself once (the two run-to-run floors). The chunk is set per ARM (`mode@CAP/BLOCK` in LELEKA_REPLAY_ARMS), so nothing is reconfigured
# between the runs and one model load serves two arms.
#
# Every arm: LELEKA_REPLAY_FORCE=1 (teacher forcing along the recorded text), LELEKA_TRACE_LOGPROBS=16 (the top-16 rows q_pair.py and
# q_tail_gate.py read), LELEKA_TRACE_PREFILL_R=1 (one residual hash per prefill chunk: the STRA-429 record, already in the engine, off by default)
# and `!tail0` (the LOSSY route tail skip of the shipped 5090 profile forced off in every arm: a lossy mode stays off unless a gate passes, and here
# it would be read as a chunk difference). LELEKA_SPEC_ARMS is unset on purpose: with spec arms the harness adds a warm-up pass, which doubles the
# prefill and moves the chunk boundaries of the measured pass.
#
# What is read afterwards, all offline and on this machine:
#   q_relabel_passes.py  the four arms as passes 0..3 of one log (for q_tail_gate.py) and as one file per arm (for q_pair.py)
#   q_tail_gate.py       --ref 0: the shipped chunk twice against 2048, and 2048 against itself; --ref 1: the shipped chunk against itself
#   q_pair.py            the same four pairs bit for bit
#   q_prefill_r.py       the per-chunk residual hashes: identical sequences at the same chunk, and the rows where the two chunkings disagree
#   q_profile_env.py     (used before the runs) the profile engine_env as exports, with the lossy route tail skip left out
#
# usage: QC_BIN=<engine test binary> QC_CAP=<directory holding the capture> bash scripts/quality/q_chunk_identity.sh [options]
#
# options:   --steps smoke,run,compare   (default all)   --shape off|prompt|reply  (default off: grid nodes only, the exact full read)
#            --chunk N                   the shipped chunk (default: prefill_capacity of QC_PROFILE)      --base N (default 2048)
#            --max-new N                 forced tokens per request (default 256; the capture's own max_new caps it)
#            --count N --first N         the window of requests (a short run on the laptop: --count 1)
#            --laptop                    take the GPU through scripts/laptop/lap_lib.sh (the owner's safety protocol) instead of the server gpu.lock
# environment: QC_CAPTURE (night5-long-256k), QC_OUT ($QC_CAP/chunk-identity), QC_PROFILE (deploy/rust-runtime/profiles/rtx5090-32g.json),
#   QC_PROFILE_ENV=0 to leave the profile's engine_env alone, QC_PREFIX_MIB, QC_GRID (the prefix grid, default = the arm's chunk), QC_EXPERT_PROFILE,
#   QC_EXPERT_SLOTS, QC_BUDGET_GIB, QC_MAX_CONTEXT, QC_GPU_LOCK (/data/leleka-e2e/gpu.lock), QC_MIN_RAM_GIB (60).
#
# The binary is built by the caller: cargo test --release --locked -p leleka-engine-qwen35-cuda --lib --no-run (add --features sm86 on the laptop),
# and QC_BIN points at the executable. On the server the caller runs this inside a holder job, so the sealed KAR memfd is inherited
# (LELEKA_STRA169_KAR_FD); the replay refuses to load the model any other way.
set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../.." && pwd)"

BIN=${QC_BIN:?QC_BIN: the engine test binary}
CAP=${QC_CAP:?QC_CAP: the directory that holds the capture}
CAPTURE=${QC_CAPTURE:-night5-long-256k}
OUT=${QC_OUT:-$CAP/chunk-identity}
PROFILE=${QC_PROFILE:-$repo/deploy/rust-runtime/profiles/rtx5090-32g.json}
SHAPE=off; BASE=${QC_BASE_CHUNK:-2048}; CHUNK=${QC_CHUNK:-}; MAX_NEW=${QC_MAX_NEW:-256}
FIRST=${QC_FIRST:-0}; COUNT=${QC_COUNT:-0}; STEPS=${QC_STEPS:-smoke,run,compare}; LAPTOP=${QC_LAPTOP:-0}
GPU_LOCK=${QC_GPU_LOCK:-/data/leleka-e2e/gpu.lock}; MIN_RAM_GIB=${QC_MIN_RAM_GIB:-60}
while [ $# -gt 0 ]; do case "$1" in
  --steps) STEPS=$2; shift 2;; --shape) SHAPE=$2; shift 2;; --chunk) CHUNK=$2; shift 2;; --base) BASE=$2; shift 2;;
  --max-new) MAX_NEW=$2; shift 2;; --count) COUNT=$2; shift 2;; --first) FIRST=$2; shift 2;; --laptop) LAPTOP=1; shift;;
  *) echo "unknown argument $1" >&2; exit 2;; esac; done
[ -x "$BIN" ] || { echo "no binary: $BIN" >&2; exit 3; }
[ -d "$CAP/$CAPTURE" ] || { echo "no capture: $CAP/$CAPTURE" >&2; exit 3; }
mkdir -p "$OUT"

prof() { python3 -I -c 'import json,sys; v=json.load(open(sys.argv[1])).get(sys.argv[2]); print("" if v is None else v)' "$PROFILE" "$1"; }
prof_mem() { python3 -I -c 'import json,sys; v=json.load(open(sys.argv[1])).get("memory",{}).get(sys.argv[2]); print("" if v is None else v)' "$PROFILE" "$1"; }
[ -n "$CHUNK" ] || CHUNK=$(prof prefill_capacity)
[ -n "$CHUNK" ] || { echo "no prefill_capacity in $PROFILE and no --chunk" >&2; exit 3; }
PREFIX_MIB=${QC_PREFIX_MIB:-$(prof_mem prefix_cache_mib)}
case "$PREFIX_MIB" in ""|auto|0|off) PREFIX_MIB=6000;; esac
BUDGET_BYTES=$(prof gpu_budget_bytes); BUDGET=${QC_BUDGET_GIB:-$(( ${BUDGET_BYTES:-32212254720} / 1073741824 ))}
arm() { printf '%s@%s/%s!tail0' "$SHAPE" "$1" "${QC_GRID:-$1}"; }
ARMS_P1="R1a=$(arm "$BASE"),R1b=$(arm "$CHUNK")"
ARMS_P2="R2a=$(arm "$CHUNK"),R2b=$(arm "$BASE")"

echo "== STRA-435 chunk identity: shipped $CHUNK against $BASE, shape $SHAPE, grid ${QC_GRID:-= chunk}, capture $CAPTURE, prefix ${PREFIX_MIB} MiB, budget ${BUDGET} GiB"
echo "== binary $(sha256sum "$BIN" | cut -d' ' -f1)  profile $(basename "$PROFILE") $(git -C "$repo" rev-parse --short HEAD 2>/dev/null)"
echo "== the profile names the ranked expert profile $(prof expert_profile): pass its path in QC_EXPERT_PROFILE (the replay reads LELEKA_ORIGINAL_SERVE_EXPERT_PROFILE)"
sha256sum "$CAP/$CAPTURE"/req-*.json > "$OUT/capture.sha256" && echo "== capture: $(wc -l < "$OUT/capture.sha256") requests, $(sha256sum "$OUT/capture.sha256" | cut -c1-16)"

common_env() {
  export LELEKA_ORIGINAL_SERVE_REPLAY=yes LELEKA_REPLAY_DIR="$CAP/$CAPTURE" LELEKA_REPLAY_FORCE=1
  export LELEKA_REPLAY_MAX_NEW="$MAX_NEW" LELEKA_REPLAY_MAX_CONTEXT="${QC_MAX_CONTEXT:-262144}"
  export LELEKA_REPLAY_PREFIX_MIB="$PREFIX_MIB" LELEKA_REPLAY_FIRST="$FIRST"
  export LELEKA_TRACE_LOGPROBS=16 LELEKA_TRACE_PREFILL_R=1 LELEKA_BRINGUP_TRACE=1 LELEKA_PREFIX_TRACE=1
  export LELEKA_ORIGINAL_SERVE_BUDGET_GIB="$BUDGET" LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS="${QC_EXPERT_SLOTS:-auto}"
  [ "$COUNT" != 0 ] && export LELEKA_REPLAY_COUNT="$COUNT"
  [ -n "${QC_EXPERT_PROFILE:-}" ] && export LELEKA_ORIGINAL_SERVE_EXPERT_PROFILE="$QC_EXPERT_PROFILE"
  unset LELEKA_SPEC_ARMS
  if [ "${QC_PROFILE_ENV:-1}" = 1 ]; then
    echo "== engine_env of the profile (the lossy route tail skip is left out; every arm forces !tail0)"
    eval "$(python3 -I "$here/q_profile_env.py" "$PROFILE")"
  fi
}

gpu_take() {
  if [ "$LAPTOP" = 1 ]; then
    # shellcheck disable=SC1090
    source "$here/../laptop/lap_lib.sh"; lap_wait_and_lock "$1"; lap_preflight "$OUT" || return 4; return 0
  fi
  for _ in $(seq 1 "${QC_LOCK_WAIT:-216}"); do
    if mkdir "$GPU_LOCK" 2>/dev/null; then echo "$1 $(date -u +%FT%TZ)" > "$GPU_LOCK/owner"; return 0; fi
    sleep 10
  done
  echo "the GPU lock is held by: $(cat "$GPU_LOCK/owner" 2>/dev/null)" >&2; return 3
}
gpu_release() {
  if [ "$LAPTOP" = 1 ]; then lap_done; else rm -f "$GPU_LOCK/owner"; rmdir "$GPU_LOCK" 2>/dev/null; fi
}

run_process() { # name arms [ENV=V ...]
  local name=$1 arms=$2 full="$OUT/$1.full"; shift 2
  local avail; avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
  echo "== $name: MemAvailable ${avail} GiB, arms $arms"; date -u +%FT%TZ | tee "$OUT/$name.start"
  [ "$LAPTOP" = 1 ] || [ "$avail" -ge "$MIN_RAM_GIB" ] || { echo "abort: less than ${MIN_RAM_GIB} GiB available" >&2; return 4; }
  gpu_take "STRA-435 chunk identity $name" || return 3
  env LELEKA_REPLAY_ARMS="$arms" "$@" nice -n 5 "$BIN" --ignored --exact --test-threads=1 --nocapture \
    backend::original_serve_replay::original_serve_replay_smoke > "$full" 2>&1
  local rc=$?; date -u +%FT%TZ >> "$OUT/$name.start"; gpu_release
  echo "rc=$rc $name: PREFILL-R $(grep -ac '^PREFILL-R' "$full") chunks, logprob windows $(grep -ac '^DBG logprobs window' "$full")"
  grep -a -E "^REPLAY-ARM|^REPLAY PASS|test result|panicked|FAILED" "$full" | cut -c1-220 | tail -10
  return $rc
}

compare_all() {
  python3 -I "$here/q_relabel_passes.py" --merge "$OUT/merged.full" --split "$OUT/arms" "$OUT/p1.full" "$OUT/p2.full" || return 1
  echo "== q_tail_gate --ref 0 (pass 1 and 2: the shipped chunk against $BASE; pass 3: $BASE against itself)"
  python3 -I "$here/q_tail_gate.py" "$OUT/merged.full" "$CAP/$CAPTURE" --ref 0 2>&1 | tee "$OUT/gate-ref0.txt" | tail -22
  echo "== q_tail_gate --ref 1 (pass 2 against pass 1: the shipped chunk against itself)"
  python3 -I "$here/q_tail_gate.py" "$OUT/merged.full" "$CAP/$CAPTURE" --ref 1 2>&1 | tee "$OUT/gate-ref1.txt" | tail -22
  echo "== q_pair, bit for bit"
  local pair a b note
  for pair in "R1a R1b the shipped chunk against $BASE, first time" "R2b R2a the shipped chunk against $BASE, second time" \
              "R1a R2b $BASE against itself, the run-to-run floor" "R1b R2a the shipped chunk against itself, the floor at $CHUNK"; do
    read -r a b note <<< "$pair"
    python3 -I "$here/q_pair.py" "$OUT/arms/$a.full" "$OUT/arms/$b.full" 2>&1 | tee "$OUT/pair-$a-vs-$b.txt" | sed "s/^/[$note] /"
  done
  echo "== the per-chunk residual hashes (STRA-429); the full table is in $OUT/prefill-r.table.txt"
  python3 -I "$here/q_prefill_r.py" "$OUT/p1.full" "$OUT/p2.full" 2>&1 | tee "$OUT/prefill-r.txt"
  python3 -I "$here/q_prefill_r.py" --table "$OUT/p1.full" "$OUT/p2.full" > "$OUT/prefill-r.table.txt"
  local floors=0
  grep -q "VERDICT: IDENTICAL" "$OUT/pair-R1a-vs-R2b.txt" && floors=$((floors + 1))
  grep -q "VERDICT: IDENTICAL" "$OUT/pair-R1b-vs-R2a.txt" && floors=$((floors + 1))
  echo "== run-to-run floors identical: $floors of 2 (a floor that is not identical means this machine cannot judge the chunk change)"
  sha256sum "$OUT"/p1.full "$OUT"/p2.full "$OUT"/merged.full
  [ "$floors" = 2 ] || return 1
}

common_env
case ",$STEPS," in *,smoke,*)
  run_process smoke "S=$(arm "$CHUNK")" LELEKA_REPLAY_COUNT=1 LELEKA_REPLAY_MAX_NEW=4 || { echo "smoke failed: $OUT/smoke.full" >&2; exit 5; }
  grep -a -q "test result: ok" "$OUT/smoke.full" || { echo "smoke did not pass: $OUT/smoke.full" >&2; exit 5; };; esac
case ",$STEPS," in *,run,*)
  run_process p1 "$ARMS_P1" || { echo "p1 did not complete: no verdict" >&2; exit 4; }
  run_process p2 "$ARMS_P2" || { echo "p2 did not complete: no verdict" >&2; exit 4; };; esac
case ",$STEPS," in *,compare,*) compare_all || { echo "the run-to-run floor is not identical: read the floor, do not read the chunk against the base" >&2; exit 6; };; esac
date -u +%FT%TZ
