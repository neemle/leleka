#!/usr/bin/env bash
# Stage 6d: copy of verify-switches-identity.sh for drafter knobs (LELEKA_DRAFT_VOCAB=en ...): the verify window is FIXED (LELEKA_SPEC=4, suffix off), so the windows do not depend on timing and
# the rows of a common context are comparable; the draft trace (idcmp) differs by design for a knob that changes the drafts. Inputs in the task directory $T (MANIFEST.sha256). Header of the original:
# draft-round identity gate (bitwise): teacher-forced replay of the 256k-class capture night5-long-256k (5 requests, recorded replies, decode capped at MAX_NEW forced tokens
# each), production shape, top-16 logprobs of every row and the draft trace (LELEKA_TRACE_DRAFT=1: every draft's ids and IEEE bits of its probabilities), seed OFF, ONE test binary
# (dt/$ID_BIN) for all processes, one process per setting, two arms in each (I1 I2: the A/A floor). HOLDER JOB (copy of footprint3-id.sh).
#   ID_BIN   test binary directory name under /data/leleka-e2e/decode/dt   (required)
#   P1_ENV   extra env of the reference process        (default: nothing)
#   P2_ENV   extra env of the changed process          (required)
#   P3_ENV .. P9_ENV   optional further processes (verify-switches-identity.sh: one setting each)
#   ID_OUT   output directory  (required)    MAX_NEW (default 240)    ADAPT (default 4: the adaptive tier swaps, as dt-id2)
#   SKIP_P1=1  reuse $ID_OUT/idP1.full of an earlier job (same binary, same environment) as the reference instead of running it again
# ~10 GPU-min a process. Verdict: q_pair (top-16 logprob rows, all common rows must be identical) and draftround-idcmp.py (the draft trace lines must be identical).
set -uo pipefail
LOCK=/data/leleka-e2e/gpu.lock
D=${D:-/data/leleka-e2e/decode/dt}          # binaries (dt/<name>), dt/tools, dt/scripts; override to run from another tree
DR=${DR:-/data/leleka-e2e/draft-round}   # tools + MANIFEST.sha256; override to run from another tree
O=${ID_OUT:?ID_OUT}
ID_BIN=${ID_BIN:?ID_BIN}
MAX_NEW=${MAX_NEW:-240}
ADAPT=${ADAPT:-4}
mkdir -p "$O"
( cd / && sha256sum --quiet -c "$DR/MANIFEST.sha256" ) || { echo "draft-round: MANIFEST.sha256 check failed" >&2; exit 3; }
export LD_LIBRARY_PATH=$HOME/cuda-toolkits/cublas-12.9.1.4/lib:$HOME/cuda-toolkits/13.2.2/lib64:${LD_LIBRARY_PATH:-}
A=$HOME/leleka-gates/assets
G=$HOME/work/gpu-runs
T=${ACCEPT_ROOT:-/data/leleka-e2e/prefill-latency/accept-knobs}
( cd "$T" && sha256sum --quiet -c MANIFEST.sha256 ) || { echo "accept-knobs inputs do not match MANIFEST.sha256" >&2; exit 3; }
CAP=$T/capture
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
for f in $D/$ID_BIN $D/tools/q_pair.py $D/tools/q_tail_gate.py $DR/tools/draftround-idcmp.py $CAP/night5-long-256k; do
  [ -e "$f" ] || { echo "missing $f" >&2; exit 3; }
done
sha256sum $D/$ID_BIN | tee $O/rt.sha256
shape="reply@8192/8192!orig!fast!nocluster!store!qpf!gpool!mspan"
# The holder's memfd may be the sparse PLE-only one (leleka seal-exec --sparse-ple, 14.9 GiB of 51.5): the test binary
# must then verify the extents (LELEKA_KAR_SPARSE_EXTENTS_SHA256) instead of reading the whole archive, which would
# touch every hole and fill the holder. Detected from the allocated size of the descriptor; a full holder keeps the old path.
unset LELEKA_KAR_SPARSE_EXTENTS_SHA256
if [ -n "${LELEKA_STRA169_KAR_FD:-}" ] && [ -e "/proc/self/fd/$LELEKA_STRA169_KAR_FD" ]; then
  read -r kar_size kar_blocks < <(stat -L -c '%s %b' "/proc/self/fd/$LELEKA_STRA169_KAR_FD")
  if [ $((kar_blocks * 512)) -lt $((kar_size / 2)) ]; then
    export LELEKA_KAR_SPARSE_EXTENTS_SHA256=${EXTENTS_SHA256:-7568b1211419a7c10a9b39a86230f75b7fa9c02839e36c9b5f2494ec7af72143}
    echo "sparse holder memfd detected ($kar_blocks blocks of 512 B for $kar_size bytes): verifying the extents"
  fi
fi
run() { # label extra-env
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
    nice -n 5 $D/$ID_BIN --ignored --exact --test-threads=1 --nocapture backend::original_serve_replay::original_serve_replay_smoke > $O/$1.full 2>&1
  echo "rc=$? label=$1"; date -u +%FT%TZ
  grep -a -E "^REPLAY #|test result|panicked|FAILED|expert cache [0-9]+ slots" $O/$1.full | cut -c1-200 | tail -14
  grep -a -c "^DRAFT " $O/$1.full
  rm -f $LOCK/owner; rmdir $LOCK 2>/dev/null
  sleep 15
}
if [ "${SKIP_P1:-0}" = 1 ]; then [ -s "$O/idP1.full" ] || { echo "SKIP_P1 set but $O/idP1.full is missing" >&2; exit 3; }; else run idP1 "${P1_ENV:-LELEKA_X=1}"; fi
run idP2 "${P2_ENV:?P2_ENV}"
PROCS="idP1 idP2"
for k in 3 4 5 6 7 8 9; do # further processes: P3_ENV .. P9_ENV, one setting each, in order (a gap ends the list)
  var="P${k}_ENV"; [ -n "${!var:-}" ] || break
  run idP$k "${!var}"; PROCS="$PROCS idP$k"
done
T=$D/tools
for p in $PROCS; do echo "== q_tail_gate $p"; python3 $T/q_tail_gate.py $O/$p.full $CAP/night5-long-256k 2>&1 | tail -8; done
python3 - <<PY
import sys
sys.path.insert(0, "$T")
import q_pair
procs = "$PROCS".split()
rows = {p: [q_pair.rows_of("$O/%s.full" % p, i) for i in (0, 1)] for p in procs}
q_pair.compare(rows["idP1"][0], rows["idP1"][1], "reference process, arm I2 against arm I1 (A/A noise floor)")
for p in procs[1:]:
    q_pair.compare(rows[p][0], rows[p][1], p + ", arm I2 against arm I1 (A/A)")
    q_pair.compare(rows["idP1"][0], rows[p][0], p + " against the reference, arm I1")
    q_pair.compare(rows["idP1"][1], rows[p][1], p + " against the reference, arm I2")
PY
for p in $PROCS; do [ $p = idP1 ] && continue; echo "== draft trace $p against idP1"; python3 -I $DR/tools/draftround-idcmp.py $O/idP1.full $O/$p.full; done
sha256sum $O/*.full
date -u +%FT%TZ
