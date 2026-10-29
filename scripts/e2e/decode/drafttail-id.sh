#!/usr/bin/env bash
# STRA-245 draft-tail: greedy/logprob identity of claude/draft-tail against claude/speed-train. Teacher-forced replay of the 256k-class capture night5-long-256k (5 requests, recorded
# replies, decode capped at 48 tokens each), production shape of rest-qpf-256k, adaptive TIER (ADAPT_EVERY=4, as the shipped engine) with a fixed window (LELEKA_SPEC=4), seed OFF,
# top-16 logprobs of every row. HOLDER JOB (like dt-id2.sh, which this is a copy of). Install:
#   cp scripts/e2e/decode/drafttail-id.sh /data/leleka-e2e/decode/dt/jobs/drafttail-id.sh
#   queue stub (~/work/gpu-runs/holder2/jobs/drafttail-id.sh):  #!/usr/bin/env bash / exec bash /data/leleka-e2e/decode/dt/jobs/drafttail-id.sh   (+ one line in jobs/PRIORITY)
# Test binaries (lib tests of leleka-runtime, `cargo test --no-run --release -p leleka-runtime --lib`): dt/rt-speedtrain (claude/speed-train 47d2d389), dt/rt-drafttail (claude/draft-tail).
# Processes (each two identical arms I1, I2 = the run-to-run control; ~8 GPU-min each, one at a time under gpu.lock):
#   idS     rt-speedtrain
#   idD     rt-drafttail                                         (all four changes at their defaults)
#   idDac   rt-drafttail with LELEKA_SERVE_DRAFT_AFTER_COMMIT=on  (the draft waits for the commit event again; attributes a difference to the draft/commit overlap)
# Verdicts (q_pair): idS I1 against I2 and idD I1 against I2 must be IDENTICAL (the replay is deterministic); idD against idS must be IDENTICAL on every common forced row. A
# difference with idDac identical to idS points at the draft/commit overlap; a difference in idDac too points at one of the host-side changes.
set -uo pipefail
LOCK=/data/leleka-e2e/gpu.lock
D=/data/leleka-e2e/decode/dt
O=/data/leleka-e2e/runs/draft-tail-id
mkdir -p $O
export LD_LIBRARY_PATH=$HOME/cuda-toolkits/cublas-12.9.1.4/lib:$HOME/cuda-toolkits/13.2.2/lib64:${LD_LIBRARY_PATH:-}
A=/home/para/work/leleka/models/leleka-gates/assets
G=$HOME/work/gpu-runs
CAP=/data/leleka-e2e/sm120/capture
export LELEKA_STRA169_KAR_PROVENANCE=$A/qwen-iq3-s-l2-v4.kar.provenance.json
export LELEKA_STRA169_IQ3S_SHARD0=$A/model/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
export LELEKA_STRA169_IQ3S_SHARD1=$A/model/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf
export LELEKA_STRA169_MTP_PACK=$A/data/mtp-rt LELEKA_STRA169_MTP_STAGING=$G/mtp-staging-own LELEKA_ORIGINAL_SERVE_BUDGET_GIB=30
export LELEKA_ORIGINAL_SERVE_EXPERT_PER_LAYER=yes LELEKA_ORIGINAL_SERVE_PCIE_FRAC=0.55
export LELEKA_SMOKE_PROMPT_CACHE=0 LELEKA_SERVE_PROFILE=1 LELEKA_GRAPH_EXEC_REUSE=off
export LELEKA_ORIGINAL_SERVE_EXPERT_PROFILE=/data/leleka-e2e/decode/assets/expert-profile-upstream.bin
export LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS=auto LELEKA_CHAIN=all
export LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=4 LELEKA_ORIGINAL_SERVE_SEED=off LELEKA_ORIGINAL_SERVE_CPU_WORKERS=1 LELEKA_SPEC=4 LELEKA_SPEC_SUFFIX=0
unset LELEKA_SERVE_DRAFT_AFTER_COMMIT
for f in $D/rt-speedtrain $D/rt-drafttail $D/tools/q_pair.py $D/tools/q_tail_gate.py $CAP/night5-long-256k; do
  [ -e "$f" ] || { echo "missing $f" >&2; exit 3; }
done
sha256sum $D/rt-speedtrain $D/rt-drafttail
shape="reply@8192/8192!orig!fast!nocluster!store!qpf!gpool!mspan"
run() { # label bin arms [extra env assignments...]
  local label=$1 bin=$2 arms=$3; shift 3
  BIN=$D/$bin
  got=0
  for i in $(seq 1 1080); do
    if mkdir $LOCK 2>/dev/null; then echo "draft-tail identity $label $(date -u +%FT%TZ)" >$LOCK/owner; got=1; break; fi
    sleep 5
  done
  [ $got = 1 ] || { echo "GPU lock held by: $(cat $LOCK/owner 2>/dev/null)"; return 3; }
  avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); echo "=== $label bin=$bin MemAvailable GiB: $avail"; free -g | sed -n 2,3p
  if [ "$avail" -lt 60 ]; then echo "abort: less than 60 GiB available"; rm -f $LOCK/owner; rmdir $LOCK; return 4; fi
  date -u +%FT%TZ
  env "$@" LELEKA_ORIGINAL_SERVE_REPLAY=yes LELEKA_BRINGUP_TRACE=1 LELEKA_REPLAY_DIR=$CAP/night5-long-256k LELEKA_PREFIX_TRACE=1 LELEKA_REPLAY_PREFIX_MIB=6000 LELEKA_TRACE_PREFILL_R=1 LELEKA_TRACE_LOGPROBS=16 \
    LELEKA_REPLAY_MAX_NEW=48 LELEKA_REPLAY_FORCE=1 LELEKA_REPLAY_ARMS=$arms \
    nice -n 5 $BIN --ignored --exact --test-threads=1 --nocapture backend::original_serve_replay::original_serve_replay_smoke > $O/$label.full 2>&1
  echo "rc=$? label=$label"; date -u +%FT%TZ
  grep -a -E "^REPLAY|test result|panicked|FAILED" $O/$label.full | cut -c1-300 | tail -8
  rm -f $LOCK/owner; rmdir $LOCK 2>/dev/null
  sleep 15
}
run idS rt-speedtrain "I1=$shape,I2=$shape" X_UNUSED=1
run idD rt-drafttail "I1=$shape,I2=$shape" X_UNUSED=1
run idDac rt-drafttail "I1=$shape,I2=$shape" LELEKA_SERVE_DRAFT_AFTER_COMMIT=on
T=$D/tools
for p in idS idD idDac; do echo "== q_tail_gate $p"; python3 $T/q_tail_gate.py $O/$p.full $CAP/night5-long-256k 2>&1 | tail -20; done
python3 - <<PY
import sys
sys.path.insert(0, "$T")
import q_pair
rows = lambda p, a: q_pair.rows_of("$O/%s.full" % p, a)
s0, s1, d0, d1, c0 = rows("idS", 0), rows("idS", 1), rows("idD", 0), rows("idD", 1), rows("idDac", 0)
q_pair.compare(s0, s1, "speed-train (rt-speedtrain), arm1 against arm0 (A/A)")
q_pair.compare(d0, d1, "draft-tail (rt-drafttail), arm1 against arm0 (A/A)")
q_pair.compare(s0, d0, "draft-tail against speed-train (arm0)")
q_pair.compare(s1, d1, "draft-tail against speed-train (arm1)")
q_pair.compare(s0, c0, "draft-tail with the draft waiting for the commit against speed-train (arm0)")
PY
sha256sum $O/*.full
date -u +%FT%TZ
