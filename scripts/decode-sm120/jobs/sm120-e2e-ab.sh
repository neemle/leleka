#!/usr/bin/env bash
# claude/decode-sm120-switches: paired A/B of the sm_120 decode switches on the real stack, the 5-turn ~245k long session (the workload of STRA-258/259 and the decode-sass trace),
# one binary, the switches toggled by LELEKA_SM120_* only. Each arm: a CUPTI window of 20 s over turn 5 (position ~243k, the decode steady state) plus the client's per-turn
# decode tok/s. Holder job (it needs the sealed KAR memfd): the queue file ~/work/gpu-runs/holder2/jobs/sm120-e2e-ab.sh only `exec`s this file.
#
#   default: ARMS="base1 all1 all2 base2" (alternating), seed off, no CUPTI window (orchestrator decision: GPU time is scarce); CUPTI=1 adds the turn-5 window,
#   ARMS="... attn gu side ..." the single-switch arms. BIN_TAG=s3 bash sm120-e2e-ab.sh
#     base  LELEKA_SM120_PERF=0                              (the path before this branch)
#     all   nothing set                                      (the branch defaults: ATTN_DAILY + GU_SWIGLU on; SIDE_MIXER stays off)
#     attn  LELEKA_SM120_PERF=0 LELEKA_SM120_ATTN_DAILY=1
#     gu    LELEKA_SM120_PERF=0 LELEKA_SM120_GU_SWIGLU=1
#     side  LELEKA_SM120_PERF=0 LELEKA_SM120_SIDE_MIXER=1
# One heavy job at a time: every arm takes /data/leleka-e2e/gpu.lock (polls 90 min, so it queues behind the decode-tail DEV), refuses to start below 60 GiB available RAM
# and releases the lock between arms. Outputs under /data/leleka-e2e/runs/sm120/<arm>/ (nothing in Git).
set -uo pipefail
LOCK=/data/leleka-e2e/gpu.lock
TAG=${BIN_TAG:-s3}
ARMS=${ARMS:-"base1 all1 all2 base2"}          # alternating order; the single-switch arms (attn gu side) and the CUPTI window are optional: ARMS=... CUPTI=1
BIN=${E2E_BIN:-/data/leleka-e2e/sm120/stack-$TAG}
LIB=/data/leleka-e2e/sm120/tools/libleleka_cupti_trace.so       # copy of ~/work/cupti-trace/libleleka_cupti_trace.so
D=/data/leleka-e2e/decode/dt                                    # the decode-tail DEV's frozen harness: run-e2e.sh with the pinned-profile guard, long-session.py with the empty-corpus guard
CORPUS=/data/leleka-e2e/decode/corpus/src/crates                # frozen corpus (MANIFEST.txt next to it), ~245k+ tokens of .rs
UP=/data/leleka-e2e/decode/assets/expert-profile-upstream.bin   # sha256 8f59b4aa8873209d... = the pinned ranked profile
WIN_S=${WIN_S:-20}
OUTROOT=/data/leleka-e2e/runs/sm120
mkdir -p $OUTROOT
sha256sum $BIN/* 2>&1 | head -5

watch_and_trigger() {  # $1 client log, $2 trigger file, $3 out dir: fire one window when the client has printed turn 4 (turn 5 starts immediately after)
  for _ in $(seq 1 30000); do
    if grep -q '"turn": 4' "$1" 2>/dev/null; then
      printf '{"seconds": %s, "out": "%s/win-turn5", "label": "turn5"}\n' "$WIN_S" "$3" >"$2.tmp" && mv "$2.tmp" "$2"
      echo "$(date +%s.%N) trigger written" >>"$3/trigger.log"; return 0
    fi
    sleep 0.2
  done
}

for arm in $ARMS; do
  got=0
  for i in $(seq 1 1080); do
    if mkdir $LOCK 2>/dev/null; then echo "DEV decode-sm120-switches $arm $(date -u +%FT%TZ)" >$LOCK/owner; got=1; break; fi
    sleep 5
  done
  [ $got = 1 ] || { echo "GPU lock held by: $(cat $LOCK/owner 2>/dev/null)"; exit 3; }
  avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
  echo "=== $arm $(date -u +%FT%TZ) MemAvailable GiB: $avail"; free -g | sed -n 2p
  if [ "$avail" -lt 60 ]; then echo "abort: less than 60 GiB available"; rm -f $LOCK/owner; rmdir $LOCK; exit 4; fi
  O=$OUTROOT/$arm; rm -rf $O; mkdir -p $O
  ( export E2E_BIN=$BIN E2E_OUT=$O
    export LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS=auto E2E_GPU_BUDGET=32212254720
    export E2E_ENGINE_ARGS="--prefix-cache-mib auto --prefix-cache-tail reply --original-prefill-capacity 8192 --prefix-cache-block 8192 --spec-min-p 0"
    export E2E_SAMPLE_S=10 LELEKA_CHAIN=all
    export LELEKA_ORIGINAL_SERVE_EXPERT_PROFILE=$UP
    export LELEKA_ORIGINAL_SERVE_SEED=off      # the candidate base config (decode-tail DEV: prompt seed off)
    [ "${CUPTI:-0}" = 1 ] && export LELEKA_CUPTI_LIB=$LIB LELEKA_CUPTI_TRIGGER=$O/cupti.trigger LCT_MAX_SECONDS=60
    case $arm in
      base*) export LELEKA_SM120_PERF=0;;
      attn*) export LELEKA_SM120_PERF=0 LELEKA_SM120_ATTN_DAILY=1;;
      gu*)   export LELEKA_SM120_PERF=0 LELEKA_SM120_GU_SWIGLU=1;;
      side*) export LELEKA_SM120_PERF=0 LELEKA_SM120_SIDE_MIXER=1;;
      allside*) export LELEKA_SM120_SIDE_MIXER=1;;
      all*)  ;;
      *) echo "unknown arm $arm"; exit 5;;
    esac
    { echo "arm=$arm"; date -u +%FT%TZ; uname -r; nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,power.limit --format=csv,noheader; sha256sum $BIN/*; env | grep -E '^(LELEKA_|E2E_)' | sort; } > $O/env-arm.txt
    export E2E_RUN_CMD="python3 -I $D/tools/long-session.py --src $CORPUS --turns 5 --target-tokens 245000 --max-output 300"
    nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,clocks_throttle_reasons.active,utilization.gpu --format=csv,noheader -l 1 >$O/smi.csv 2>&1 &
    SMI=$!
    W=
    if [ "${CUPTI:-0}" = 1 ]; then watch_and_trigger $O/client.log $O/cupti.trigger $O & W=$!; fi
    bash $D/scripts/e2e/run-e2e.sh 2>&1 | grep -a -E "^\{|expert cache|PREFILL-PROFILE|request outcome|ready after|rc=|refus|error|Error|sm120|long_session|client exit|\[lct\]" | cut -c1-400
    if [ "${CUPTI:-0}" = 1 ]; then for _ in $(seq 1 60); do [ -e $O/cupti.trigger.done ] && break; sleep 1; done; fi
    kill $W $SMI 2>/dev/null
    # trust check: the last turn must have >= 200k input tokens
    python3 - "$O" <<'PYC'
import json, sys, glob
o = sys.argv[1]
try:
    r = json.load(open(o + "/long-session.json"))
    res = r["results"] if isinstance(r, dict) and "results" in r else r
    last = res[-1]
    print("TRUST", o, "turns", len(res), "last_turn_input_tokens", last.get("input_tokens"), "OK" if (last.get("input_tokens") or 0) >= 200000 else "NOT-A-245K-SESSION")
except Exception as e:
    print("TRUST", o, "unreadable", e)
PYC
    echo "run-e2e done $arm $(date -u +%FT%TZ)" )
  rm -f $LOCK/owner; rmdir $LOCK 2>/dev/null
  sleep 15
done
echo "all arms done $(date -u +%FT%TZ)"
