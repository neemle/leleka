#!/usr/bin/env bash
# claude/cpu-service2 identity gate (eager admission + q8_k; legacy = LELEKA_Q8K=legacy LELEKA_CPU_ADMIT_EAGER=off = main): the AVX2 q8_k of the CPU group's tokens and the vectorized token/output checks (defaults of the branch) against the same binary with
# LELEKA_Q8K=legacy (main's scalar q8_k and element-wise checks), at an EQUAL FIXED slot count. Expectation: BITWISE identity.
# HOLDER JOB (copy of cpu-service-id.sh): replay of night5-long-256k, 5 requests, 48 forced tokens, static tier, EXPERT_SLOTS=8000, seed OFF, LELEKA_SPEC=4, RT directory set,
# ONE test binary (dt/rt-cs2e):  p1 idLegacy  LELEKA_Q8K=legacy, two arms (A/A floor)   p2 idNew  defaults, two arms.   ~20 min.
# Install: cp scripts/e2e/decode/cpu-service2e-id.sh /data/leleka-e2e/decode/dt/jobs/; stub ~/work/gpu-runs/holder2/jobs/cpu-service2e-id.sh.
set -uo pipefail
LOCK=/data/leleka-e2e/gpu.lock
D=/data/leleka-e2e/decode/dt
O=/data/leleka-e2e/runs/cpu-service2e-id
mkdir -p $O
export LD_LIBRARY_PATH=$HOME/cuda-toolkits/cublas-12.9.1.4/lib:$HOME/cuda-toolkits/13.2.2/lib64:${LD_LIBRARY_PATH:-}
A=$HOME/leleka-gates/assets
G=$HOME/work/gpu-runs
CAP=/data/leleka-e2e/sm120/capture
export LELEKA_STRA169_KAR_PROVENANCE=$A/qwen-iq3-s-l2-v4.kar.provenance.json
export LELEKA_STRA169_IQ3S_SHARD0=$A/model/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
export LELEKA_STRA169_IQ3S_SHARD1=$A/model/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf
export LELEKA_STRA169_MTP_PACK=$A/data/mtp-rt LELEKA_STRA169_MTP_STAGING=$G/mtp-staging-own LELEKA_ORIGINAL_SERVE_BUDGET_GIB=30
export LELEKA_ORIGINAL_SERVE_EXPERT_PER_LAYER=yes LELEKA_ORIGINAL_SERVE_PCIE_FRAC=0.55
export LELEKA_SMOKE_PROMPT_CACHE=0 LELEKA_SERVE_PROFILE=1 LELEKA_GRAPH_EXEC_REUSE=off
export LELEKA_ORIGINAL_SERVE_EXPERT_PROFILE=/data/leleka-e2e/decode/assets/expert-profile-upstream.bin
export LELEKA_ORIGINAL_SERVE_RT_DIR=$A/data/mtp-rt
export LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS=8000 LELEKA_CHAIN=all
export LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=0 LELEKA_ORIGINAL_SERVE_SEED=off LELEKA_ORIGINAL_SERVE_CPU_WORKERS=1 LELEKA_SPEC=4 LELEKA_SPEC_SUFFIX=0
unset LELEKA_SERVE_DRAFT_AFTER_COMMIT LELEKA_PROMPT_EMBED_ALIAS LELEKA_VRAM_LEDGER LELEKA_DENSE_SLAB LELEKA_FOOTPRINT_LEGACY LELEKA_IQ_SINGLE LELEKA_SINK_SCAN LELEKA_OPEN_CACHE LELEKA_Q8K LELEKA_IQ_MULTI LELEKA_POOL_TIMING LELEKA_POOL_TASKS_PER_THREAD LELEKA_CPU_ADMIT_EAGER
for f in $D/rt-cs2e $D/tools/q_pair.py $D/tools/q_tail_gate.py $CAP/night5-long-256k; do
  [ -e "$f" ] || { echo "missing $f" >&2; exit 3; }
done
sha256sum $D/rt-cs2e
shape="reply@8192/8192!orig!fast!nocluster!store!qpf!gpool!mspan"
run() { # label bin extra-env arms
  BIN=$D/$2
  got=0
  for i in $(seq 1 1080); do
    if mkdir $LOCK 2>/dev/null; then echo "cpu-service2 identity $1 $(date -u +%FT%TZ)" >$LOCK/owner; got=1; break; fi
    sleep 5
  done
  [ $got = 1 ] || { echo "GPU lock held by: $(cat $LOCK/owner 2>/dev/null)"; return 3; }
  avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); echo "=== $1 bin=$2 extra=[$3] MemAvailable GiB: $avail"; free -g | sed -n 2,3p
  if [ "$avail" -lt 60 ]; then echo "abort: less than 60 GiB available"; rm -f $LOCK/owner; rmdir $LOCK; return 4; fi
  date -u +%FT%TZ
  env $3 LELEKA_ORIGINAL_SERVE_REPLAY=yes LELEKA_BRINGUP_TRACE=1 LELEKA_REPLAY_DIR=$CAP/night5-long-256k LELEKA_PREFIX_TRACE=1 LELEKA_REPLAY_PREFIX_MIB=6000 LELEKA_TRACE_PREFILL_R=1 LELEKA_TRACE_LOGPROBS=16 \
    LELEKA_REPLAY_MAX_NEW=48 LELEKA_REPLAY_FORCE=1 LELEKA_REPLAY_ARMS=$4 \
    nice -n 5 $BIN --ignored --exact --test-threads=1 --nocapture backend::original_serve_replay::original_serve_replay_smoke > $O/$1.full 2>&1
  echo "rc=$? label=$1"; date -u +%FT%TZ
  grep -a -E "^REPLAY|test result|panicked|FAILED|expert cache [0-9]+ slots|leleka-serve dense weights" $O/$1.full | cut -c1-300 | tail -10
  rm -f $LOCK/owner; rmdir $LOCK 2>/dev/null
  sleep 15
}
run idLegacy rt-cs2e "LELEKA_Q8K=legacy LELEKA_CPU_ADMIT_EAGER=off" "I1=$shape,I2=$shape"
run idNew rt-cs2e "LELEKA_X=1" "I1=$shape,I2=$shape"
T=$D/tools
PROCS="idLegacy idNew"
for p in $PROCS; do echo "== q_tail_gate $p"; python3 $T/q_tail_gate.py $O/$p.full $CAP/night5-long-256k 2>&1 | tail -12; done
python3 - <<PY
import sys
sys.path.insert(0, "$T")
import q_pair
rows = {p: [q_pair.rows_of("$O/%s.full" % p, i) for i in (0, 1)] for p in ("idLegacy", "idNew")}
q_pair.compare(rows["idLegacy"][0], rows["idLegacy"][1], "legacy q8_k, arm1 against arm0 (A/A noise floor)")
q_pair.compare(rows["idNew"][0], rows["idNew"][1], "new q8_k, arm1 against arm0 (A/A)")
q_pair.compare(rows["idLegacy"][0], rows["idNew"][0], "new against legacy, arm0")
q_pair.compare(rows["idLegacy"][1], rows["idNew"][1], "new against legacy, arm1")
PY
sha256sum $O/*.full
date -u +%FT%TZ
