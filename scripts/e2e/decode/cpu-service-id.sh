#!/usr/bin/env bash
# claude/cpu-service identity gate: the register-built single-token IQ3_S/IQ3_XXS dot and the vectorized finiteness scan (defaults of the branch), and LELEKA_OPEN_CACHE=on, against the
# same binary with LELEKA_IQ_SINGLE=legacy LELEKA_SINK_SCAN=legacy (= main's arithmetic and guard), at an EQUAL FIXED slot count. Expectation: BITWISE identity (0 flips, max |dlogprob| 0).
# HOLDER JOB (copy of footprint3-id.sh): teacher-forced replay of the 256k-class capture night5-long-256k (5 requests, recorded replies, decode capped at 48 tokens each), production shape,
# top-16 logprobs of every row, STATIC tier, EXPERT_SLOTS=8000 per-layer (many CPU-served experts: the changed kernel runs on most layers), seed OFF, LELEKA_SPEC=4, RT directory set,
# ONE test binary (dt/rt-cpuservice) for every process:
#   p1 idLegacy  LELEKA_IQ_SINGLE=legacy LELEKA_SINK_SCAN=legacy, two identical arms I1 I2 (the A/A noise floor, expected 0)
#   p2 idNew     defaults, two arms
#   p3 idOC      defaults + LELEKA_OPEN_CACHE=on, two arms
# ~8 GPU-min a process, one at a time under gpu.lock; about 30 min.
# Install: cp scripts/e2e/decode/cpu-service-id.sh /data/leleka-e2e/decode/dt/jobs/; stub ~/work/gpu-runs/holder2/jobs/cpu-service-id.sh (exec bash that file).
set -uo pipefail
LOCK=/data/leleka-e2e/gpu.lock
D=/data/leleka-e2e/decode/dt
O=/data/leleka-e2e/runs/cpu-service-id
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
unset LELEKA_SERVE_DRAFT_AFTER_COMMIT LELEKA_PROMPT_EMBED_ALIAS LELEKA_VRAM_LEDGER LELEKA_DENSE_SLAB LELEKA_FOOTPRINT_LEGACY LELEKA_IQ_SINGLE LELEKA_SINK_SCAN LELEKA_OPEN_CACHE
for f in $D/rt-cpuservice $D/tools/q_pair.py $D/tools/q_tail_gate.py $CAP/night5-long-256k; do
  [ -e "$f" ] || { echo "missing $f" >&2; exit 3; }
done
sha256sum $D/rt-cpuservice
shape="reply@8192/8192!orig!fast!nocluster!store!qpf!gpool!mspan"
run() { # label bin extra-env arms
  BIN=$D/$2
  got=0
  for i in $(seq 1 1080); do
    if mkdir $LOCK 2>/dev/null; then echo "cpu-service identity $1 $(date -u +%FT%TZ)" >$LOCK/owner; got=1; break; fi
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
run idLegacy rt-cpuservice "LELEKA_IQ_SINGLE=legacy LELEKA_SINK_SCAN=legacy" "I1=$shape,I2=$shape"
run idNew rt-cpuservice "LELEKA_X=1" "I1=$shape,I2=$shape"
run idOC rt-cpuservice "LELEKA_OPEN_CACHE=on" "I1=$shape,I2=$shape"
T=$D/tools
PROCS="idLegacy idNew idOC"
for p in $PROCS; do echo "== q_tail_gate $p"; python3 $T/q_tail_gate.py $O/$p.full $CAP/night5-long-256k 2>&1 | tail -12; done
python3 - <<PY
import sys
sys.path.insert(0, "$T")
import q_pair
rows = {p: [q_pair.rows_of("$O/%s.full" % p, i) for i in (0, 1)] for p in ("idLegacy", "idNew", "idOC")}
q_pair.compare(rows["idLegacy"][0], rows["idLegacy"][1], "legacy CPU service, arm1 against arm0 (A/A noise floor)")
q_pair.compare(rows["idNew"][0], rows["idNew"][1], "new CPU service, arm1 against arm0 (A/A)")
q_pair.compare(rows["idLegacy"][0], rows["idNew"][0], "new against legacy, arm0")
q_pair.compare(rows["idLegacy"][1], rows["idNew"][1], "new against legacy, arm1")
q_pair.compare(rows["idLegacy"][0], rows["idOC"][0], "open cache against legacy, arm0")
q_pair.compare(rows["idLegacy"][1], rows["idOC"][1], "open cache against legacy, arm1")
PY
sha256sum $O/*.full
date -u +%FT%TZ
