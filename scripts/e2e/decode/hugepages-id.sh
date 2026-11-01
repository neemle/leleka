#!/usr/bin/env bash
# claude/hugepages identity gate: LELEKA_HUGEPAGES=on (the resident expert banks in 2 MiB-aligned huge-page mappings) against the same binary without it, at an EQUAL FIXED slot count.
# A pure memory-placement change: expectation BITWISE identity (0 flips, max |dlogprob| 0).
# HOLDER JOB (copy of cpu-service-id.sh): teacher-forced replay of the 256k-class capture night5-long-256k (5 requests, recorded replies, decode capped at 48 tokens each), production shape,
# top-16 logprobs of every row, STATIC tier, EXPERT_SLOTS=8000 per-layer (7 % of entries CPU-served, 5 % PCIe: both readers of the banks run), seed OFF, LELEKA_SPEC=4, ONE test binary
# (/data/leleka-e2e/hugepages/rt-hugepages) for every process:
#   p1 idOff  defaults (heap banks), two identical arms I1 I2 (the A/A noise floor, expected 0)
#   p2 idOn   LELEKA_HUGEPAGES=on, two arms
# ~8 GPU-min a process, one at a time under gpu.lock; about 20 min. Models from the work folder (/home/para/work/leleka/models), MTP staging in the task directory.
# Stub ~/work/gpu-runs/holder2/jobs/hp-id.sh = exec bash /data/leleka-e2e/hugepages/tools/hugepages-id.sh
set -uo pipefail
LOCK=/data/leleka-e2e/gpu.lock
HP=/data/leleka-e2e/hugepages
D=/data/leleka-e2e/decode/dt
O=/data/leleka-e2e/runs/hugepages-id
mkdir -p $O
install -d -m 0700 $HP/mtp-staging; chmod 0700 $HP/mtp-staging   # the MTP staging directory must be private (0700) or the binding refuses (Metadata)
( cd / && sha256sum --quiet -c "$HP/MANIFEST.sha256" ) || { echo "hugepages: MANIFEST.sha256 check failed" >&2; exit 3; }
export LD_LIBRARY_PATH=$HOME/cuda-toolkits/cublas-12.9.1.4/lib:$HOME/cuda-toolkits/13.2.2/lib64:${LD_LIBRARY_PATH:-}
A=/home/para/work/leleka/models/leleka-gates/assets
CAP=/data/leleka-e2e/sm120/capture
export LELEKA_STRA169_KAR_PROVENANCE=$A/qwen-iq3-s-l2-v4.kar.provenance.json
export LELEKA_STRA169_IQ3S_SHARD0=$A/model/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
export LELEKA_STRA169_IQ3S_SHARD1=$A/model/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf
export LELEKA_STRA169_MTP_PACK=$A/data/mtp-rt LELEKA_STRA169_MTP_STAGING=$HP/mtp-staging LELEKA_ORIGINAL_SERVE_BUDGET_GIB=30
export LELEKA_ORIGINAL_SERVE_EXPERT_PER_LAYER=yes LELEKA_ORIGINAL_SERVE_PCIE_FRAC=0.55
export LELEKA_SMOKE_PROMPT_CACHE=0 LELEKA_SERVE_PROFILE=1 LELEKA_GRAPH_EXEC_REUSE=off
export LELEKA_ORIGINAL_SERVE_EXPERT_PROFILE=/data/leleka-e2e/decode/assets/expert-profile-upstream.bin
export LELEKA_ORIGINAL_SERVE_RT_DIR=$A/data/mtp-rt
export LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS=8000 LELEKA_CHAIN=all
export LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=0 LELEKA_ORIGINAL_SERVE_SEED=off LELEKA_ORIGINAL_SERVE_CPU_WORKERS=1 LELEKA_SPEC=4 LELEKA_SPEC_SUFFIX=0
unset LELEKA_SERVE_DRAFT_AFTER_COMMIT LELEKA_PROMPT_EMBED_ALIAS LELEKA_VRAM_LEDGER LELEKA_DENSE_SLAB LELEKA_FOOTPRINT_LEGACY LELEKA_IQ_SINGLE LELEKA_SINK_SCAN LELEKA_OPEN_CACHE LELEKA_HUGEPAGES LELEKA_BANK_THP
RT=$HP/rt-hugepages
for f in $RT $D/tools/q_pair.py $D/tools/q_tail_gate.py $CAP/night5-long-256k $LELEKA_STRA169_IQ3S_SHARD0; do
  [ -e "$f" ] || { echo "missing $f" >&2; exit 3; }
done
sha256sum $RT
shape="reply@8192/8192!orig!fast!nocluster!store!qpf!gpool!mspan"
run() { # label extra-env arms
  got=0
  for i in $(seq 1 1080); do
    if mkdir $LOCK 2>/dev/null; then echo "hugepages identity $1 $(date -u +%FT%TZ)" >$LOCK/owner; got=1; break; fi
    sleep 5
  done
  [ $got = 1 ] || { echo "GPU lock held by: $(cat $LOCK/owner 2>/dev/null)"; return 3; }
  avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); echo "=== $1 extra=[$2] MemAvailable GiB: $avail"; free -g | sed -n 2,3p
  if [ "$avail" -lt 60 ]; then echo "abort: less than 60 GiB available"; rm -f $LOCK/owner; rmdir $LOCK; return 4; fi
  date -u +%FT%TZ
  ( while sleep 20; do p=$(pgrep -f "$RT" | head -1); [ -n "$p" ] && echo "$(date +%T) $(grep -E '^(Rss|AnonHugePages|Private_Hugetlb)' /proc/$p/smaps_rollup 2>/dev/null | tr -s ' ' | tr '\n' ' ') $(grep VmPin /proc/$p/status 2>/dev/null)"; done > $O/$1.smaps.txt 2>/dev/null ) & SAMP=$!
  env $2 LELEKA_ORIGINAL_SERVE_REPLAY=yes LELEKA_BRINGUP_TRACE=1 LELEKA_REPLAY_DIR=$CAP/night5-long-256k LELEKA_PREFIX_TRACE=1 LELEKA_REPLAY_PREFIX_MIB=6000 LELEKA_TRACE_PREFILL_R=1 LELEKA_TRACE_LOGPROBS=16 \
    LELEKA_REPLAY_MAX_NEW=48 LELEKA_REPLAY_FORCE=1 LELEKA_REPLAY_ARMS=$3 \
    nice -n 5 $RT --ignored --exact --test-threads=1 --nocapture backend::original_serve_replay::original_serve_replay_smoke > $O/$1.full 2>&1
  echo "rc=$? label=$1"; date -u +%FT%TZ
  kill $SAMP 2>/dev/null
  grep -a -E "^REPLAY|test result|panicked|FAILED|expert cache [0-9]+ slots|leleka-serve dense weights|leleka-hugepages" $O/$1.full | cut -c1-300 | tail -12
  tail -3 $O/$1.smaps.txt
  rm -f $LOCK/owner; rmdir $LOCK 2>/dev/null
  sleep 15
}
run idOff "LELEKA_X=1" "I1=$shape,I2=$shape"
run idOn "LELEKA_HUGEPAGES=on" "I1=$shape,I2=$shape"
T=$D/tools
for p in idOff idOn; do echo "== q_tail_gate $p"; python3 $T/q_tail_gate.py $O/$p.full $CAP/night5-long-256k 2>&1 | tail -12; done
python3 - <<PY
import sys
sys.path.insert(0, "$T")
import q_pair
rows = {p: [q_pair.rows_of("$O/%s.full" % p, i) for i in (0, 1)] for p in ("idOff", "idOn")}
q_pair.compare(rows["idOff"][0], rows["idOff"][1], "heap banks, arm1 against arm0 (A/A noise floor)")
q_pair.compare(rows["idOn"][0], rows["idOn"][1], "huge-page banks, arm1 against arm0 (A/A)")
q_pair.compare(rows["idOff"][0], rows["idOn"][0], "huge-page against heap banks, arm0")
q_pair.compare(rows["idOff"][1], rows["idOn"][1], "huge-page against heap banks, arm1")
PY
sha256sum $O/*.full
date -u +%FT%TZ
