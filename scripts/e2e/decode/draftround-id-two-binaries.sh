#!/usr/bin/env bash
# Two-binary draft-round identity gate (bitwise): draftround-id.sh with a different test binary per process, for a change that has no environment switch (a kernel, a data layout).
# Teacher-forced replay of the 256k-class capture night5-long-256k (5 requests, recorded replies, MAX_NEW forced tokens each), production shape, top-16 logprobs of every row and the
# draft trace (LELEKA_TRACE_DRAFT=1), seed OFF, one process per (binary, setting), two arms in each (I1 I2: the A/A floor). HOLDER JOB.
#   BASE_BIN, NEW_BIN   test binary names under $D (required): the tree without the change, the tree with it
#   ID_OUT              output directory (required)    MAX_NEW (default 240)    ADAPT (default 4)
#   SECOND_ENV          optional second setting, run again with both binaries (e.g. LELEKA_ORIGINAL_SERVE_CPU_WORKERS=15, the production pool size; the script default is 1 worker)
# Processes: idP1 = BASE_BIN, idP2 = NEW_BIN (default setting); with SECOND_ENV: idP3 = BASE_BIN, idP4 = NEW_BIN. ~10 GPU-min a process.
# Verdict: q_pair (top-16 logprob rows, all common rows identical, A/A floor inside each process) and draftround-idcmp.py (draft trace lines identical), new against base at each setting.
set -uo pipefail
LOCK=/data/leleka-e2e/gpu.lock
D=${D:-/data/leleka-e2e/decode/dt}          # binaries (dt/<name>), dt/tools, dt/scripts; override to run from another tree
DR=${DR:-/data/leleka-e2e/draft-round}   # tools + MANIFEST.sha256; override to run from another tree
O=${ID_OUT:?ID_OUT}
BASE_BIN=${BASE_BIN:?BASE_BIN}; NEW_BIN=${NEW_BIN:?NEW_BIN}
MAX_NEW=${MAX_NEW:-240}
ADAPT=${ADAPT:-4}
mkdir -p "$O"
( cd / && sha256sum --quiet -c "$DR/MANIFEST.sha256" ) || { echo "draft-round: MANIFEST.sha256 check failed" >&2; exit 3; }
export LD_LIBRARY_PATH=$HOME/cuda-toolkits/cublas-12.9.1.4/lib:$HOME/cuda-toolkits/13.2.2/lib64:${LD_LIBRARY_PATH:-}
A=$HOME/leleka-gates/assets
G=$HOME/work/gpu-runs
CAP=/data/leleka-e2e/sm120/capture
export LELEKA_STRA169_KAR_PROVENANCE=$A/qwen-iq3-s-l2-v4.kar.provenance.json
export LELEKA_STRA169_IQ3S_SHARD0=$A/model/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
export LELEKA_STRA169_IQ3S_SHARD1=$A/model/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf
export LELEKA_STRA169_MTP_PACK=$A/data/mtp-rt LELEKA_STRA169_MTP_STAGING=$G/mtp-staging-own LELEKA_ORIGINAL_SERVE_BUDGET_GIB=30
export LELEKA_ORIGINAL_SERVE_EXPERT_PER_LAYER=yes LELEKA_ORIGINAL_SERVE_PCIE_FRAC=0.45
export LELEKA_SMOKE_PROMPT_CACHE=0 LELEKA_SERVE_PROFILE=1 LELEKA_GRAPH_EXEC_REUSE=off
export LELEKA_ORIGINAL_SERVE_EXPERT_PROFILE=/data/leleka-e2e/decode/assets/expert-profile-upstream.bin
export LELEKA_ORIGINAL_SERVE_RT_DIR=$A/data/mtp-rt
export LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS=8000 LELEKA_CHAIN=all
export LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=$ADAPT LELEKA_ORIGINAL_SERVE_SEED=off LELEKA_ORIGINAL_SERVE_CPU_WORKERS=1 LELEKA_SPEC=4 LELEKA_SPEC_SUFFIX=0
unset LELEKA_SERVE_DRAFT_AFTER_COMMIT LELEKA_PROMPT_EMBED_ALIAS LELEKA_VRAM_LEDGER LELEKA_DENSE_SLAB LELEKA_FOOTPRINT_LEGACY LELEKA_SM120_ATTN_DAILY_MTP LELEKA_DRAFT_FUSED_COMMIT LELEKA_DRAFT_ROUND
for f in $D/$BASE_BIN $D/$NEW_BIN $D/tools/q_pair.py $D/tools/q_tail_gate.py $DR/tools/draftround-idcmp.py $CAP/night5-long-256k; do
  [ -e "$f" ] || { echo "missing $f" >&2; exit 3; }
done
sha256sum $D/$BASE_BIN $D/$NEW_BIN | tee $O/rt.sha256
shape="reply@8192/8192!orig!fast!nocluster!store!qpf!gpool!mspan"
run() { # label extra-env binary
  got=0
  for i in $(seq 1 1080); do
    if mkdir $LOCK 2>/dev/null; then echo "draft-round identity $1 $(date -u +%FT%TZ)" >$LOCK/owner; got=1; break; fi
    sleep 5
  done
  [ $got = 1 ] || { echo "GPU lock held by: $(cat $LOCK/owner 2>/dev/null)"; return 3; }
  avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); echo "=== $1 extra=[$2] MemAvailable GiB: $avail"
  if [ "$avail" -lt 60 ]; then echo "abort: less than 60 GiB available"; rm -f $LOCK/owner; rmdir $LOCK; return 4; fi
  date -u +%FT%TZ
  env $2 LELEKA_TRACE_DRAFT=1 LELEKA_ORIGINAL_SERVE_REPLAY=yes LELEKA_BRINGUP_TRACE=1 LELEKA_REPLAY_DIR=$CAP/night5-long-256k LELEKA_PREFIX_TRACE=1 LELEKA_REPLAY_PREFIX_MIB=6000 LELEKA_TRACE_PREFILL_R=1 LELEKA_TRACE_LOGPROBS=16 \
    LELEKA_REPLAY_MAX_NEW=$MAX_NEW LELEKA_REPLAY_FORCE=1 LELEKA_REPLAY_ARMS="I1=$shape,I2=$shape" \
    nice -n 5 $D/$3 --ignored --exact --test-threads=1 --nocapture backend::original_serve_replay::original_serve_replay_smoke > $O/$1.full 2>&1
  echo "rc=$? label=$1"; date -u +%FT%TZ
  grep -a -E "^REPLAY #|test result|panicked|FAILED|expert cache [0-9]+ slots" $O/$1.full | cut -c1-200 | tail -14
  grep -a -c "^DRAFT " $O/$1.full
  rm -f $LOCK/owner; rmdir $LOCK 2>/dev/null
  sleep 15
}
run idP1 "LELEKA_X=1" $BASE_BIN
run idP2 "LELEKA_X=1" $NEW_BIN
PROCS="idP1 idP2"
if [ -n "${SECOND_ENV:-}" ]; then run idP3 "$SECOND_ENV" $BASE_BIN; run idP4 "$SECOND_ENV" $NEW_BIN; PROCS="idP1 idP2 idP3 idP4"; fi
T=$D/tools
for p in $PROCS; do echo "== q_tail_gate $p"; python3 $T/q_tail_gate.py $O/$p.full $CAP/night5-long-256k 2>&1 | tail -8; done
python3 - <<PY
import sys
sys.path.insert(0, "$T")
import q_pair
procs = "$PROCS".split()
rows = {p: [q_pair.rows_of("$O/%s.full" % p, i) for i in (0, 1)] for p in procs}
for p in procs:
    q_pair.compare(rows[p][0], rows[p][1], p + ", arm I2 against arm I1 (A/A noise floor)")
for base, new in (("idP1", "idP2"), ("idP3", "idP4")):
    if base in rows:
        q_pair.compare(rows[base][0], rows[new][0], new + " (new) against " + base + " (base), arm I1")
        q_pair.compare(rows[base][1], rows[new][1], new + " (new) against " + base + " (base), arm I2")
PY
for pair in "idP1 idP2" "idP3 idP4"; do set -- $pair; [ -s $O/$2.full ] || continue; echo "== draft trace $2 (new) against $1 (base)"; python3 -I $DR/tools/draftround-idcmp.py $O/$1.full $O/$2.full; done
