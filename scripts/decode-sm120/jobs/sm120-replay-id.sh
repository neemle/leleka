#!/usr/bin/env bash
# claude/decode-sm120-switches identity gate (gate I) on the real model: teacher-forced replay of the 256k-class capture night5-long-256k (5 requests, 45,766..243k prompt tokens,
# recorded replies, decode capped at 48 tokens each), production shape of rest-qpf-256k (chunk 8192, grid 8192, sized slots), top-16 log-probabilities of every row.
# Arm B = the sm_120 switches off (!noattn!nogus!noside), arm A = on (!attn!gus!side). A second stack in one process can fail to open, so two arms a process:
#   process 1: B1 (all off) vs A1 (ATTN_DAILY + GU_SWIGLU)   process 2: A2 vs B2, the order reversed   (SIDE_TEST=1 adds process 3: B3 vs S1 = SIDE_MIXER only)
# Expectation: every top-16 row identical (d_top1 0, dmax16 0, 0 argmax flips). Holder job: the queue file only `exec`s this one. One heavy job at a time (gpu.lock, 60 GiB check).
set -uo pipefail
LOCK=/data/leleka-e2e/gpu.lock
O=/data/leleka-e2e/runs/sm120-id
BIN=${BIN:-/data/leleka-e2e/sm120/rt-r2}
mkdir -p $O
export LD_LIBRARY_PATH=$HOME/cuda-toolkits/cublas-12.9.1.4/lib:$HOME/cuda-toolkits/13.2.2/lib64:${LD_LIBRARY_PATH:-}
A=/home/para/work/leleka/models/leleka-gates/assets
G=$HOME/work/gpu-runs
CAP=/data/leleka-e2e/sm120/capture                 # copy of ~/work/codex-e2e/capture/night5-long-256k
export LELEKA_STRA169_KAR_PROVENANCE=$A/qwen-iq3-s-l2-v4.kar.provenance.json
export LELEKA_STRA169_IQ3S_SHARD0=$A/model/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
export LELEKA_STRA169_IQ3S_SHARD1=$A/model/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf
export LELEKA_STRA169_MTP_PACK=$A/data/mtp-rt LELEKA_STRA169_MTP_STAGING=$G/mtp-staging-own LELEKA_ORIGINAL_SERVE_BUDGET_GIB=30
export LELEKA_ORIGINAL_SERVE_EXPERT_PER_LAYER=yes LELEKA_ORIGINAL_SERVE_PCIE_FRAC=0.55
export LELEKA_SMOKE_PROMPT_CACHE=0 LELEKA_SERVE_PROFILE=1 LELEKA_GRAPH_EXEC_REUSE=off
export LELEKA_ORIGINAL_SERVE_REPLAY=yes   # the replay smoke refuses to run without this opt-in
export LELEKA_ORIGINAL_SERVE_EXPERT_PROFILE=/data/leleka-e2e/decode/assets/expert-profile-upstream.bin   # the pinned ranked profile (the placeholder is not used)
export LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS=auto LELEKA_CHAIN=all
export LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=0 LELEKA_ORIGINAL_SERVE_SEED=off LELEKA_ORIGINAL_SERVE_CPU_WORKERS=1 LELEKA_SPEC=4 LELEKA_SPEC_SUFFIX=0
sha256sum $BIN
shape="reply@8192/8192!orig!fast!nocluster!store!qpf!gpool!mspan"
run() { # label arms [ENV=V ...]   (returns the test's rc; the extra ENV=V win over the defaults)
  local label=$1 arms=$2; shift 2
  got=0
  for i in $(seq 1 1080); do
    if mkdir $LOCK 2>/dev/null; then echo "DEV decode-sm120-switches replay $label $(date -u +%FT%TZ)" >$LOCK/owner; got=1; break; fi
    sleep 5
  done
  [ $got = 1 ] || { echo "GPU lock held by: $(cat $LOCK/owner 2>/dev/null)"; return 3; }
  avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); echo "=== $label MemAvailable GiB: $avail"; free -g | sed -n 2p
  if [ "$avail" -lt 60 ]; then echo "abort: less than 60 GiB available"; rm -f $LOCK/owner; rmdir $LOCK; return 4; fi
  date -u +%FT%TZ
  env LELEKA_BRINGUP_TRACE=1 LELEKA_REPLAY_DIR=$CAP/night5-long-256k LELEKA_PREFIX_TRACE=1 LELEKA_REPLAY_PREFIX_MIB=6000 LELEKA_TRACE_PREFILL_R=1 LELEKA_TRACE_LOGPROBS=16 \
    LELEKA_REPLAY_MAX_NEW=48 LELEKA_REPLAY_FORCE=1 LELEKA_REPLAY_ARMS=$arms "$@" \
    nice -n 5 $BIN --ignored --exact --test-threads=1 --nocapture backend::original_serve_replay::original_serve_replay_smoke > $O/$label.full 2>&1
  local rc=$?
  echo "rc=$rc label=$label"; date -u +%FT%TZ
  grep -a -E "^REPLAY|test result|panicked|FAILED|sm120" $O/$label.full | cut -c1-300 | tail -14
  rm -f $LOCK/owner; rmdir $LOCK 2>/dev/null
  sleep 15
  return $rc
}
# smoke first (the first request only, 4 forced tokens, one arm with the switches on): a bad environment fails here, not after 35 minutes
run smoke "SM=${shape}!attn!gus!noside" LELEKA_REPLAY_COUNT=1 LELEKA_REPLAY_MAX_NEW=4 || { echo "smoke failed, see $O/smoke.full"; exit 5; }
grep -a -q "test result: ok" $O/smoke.full || { echo "smoke did not pass, see $O/smoke.full"; exit 5; }
run p1 "B1=${shape}!noattn!nogus!noside,A1=${shape}!attn!gus!noside"
run p2 "A2=${shape}!attn!gus!noside,B2=${shape}!noattn!nogus!noside"
PS="p1 p2"
if [ "${SIDE_TEST:-0}" = 1 ]; then   # optional, only when GPU time is free: SIDE_MIXER alone against all off
  run p3 "B3=${shape}!noattn!nogus!noside,S1=${shape}!noattn!nogus!side"; PS="p1 p2 p3"
fi
for p in $PS; do
  echo "== q_tail_gate $p (arm index = pass: 0 first arm = reference, 1 second)"
  python3 /data/leleka-e2e/sm120/tools/q_tail_gate.py $O/$p.full $CAP/night5-long-256k 2>&1 | tail -30
done
sha256sum $O/*.full
date -u +%FT%TZ
