#!/usr/bin/env bash
# KAR level-2 PLE against GGUF PLE in the Leleka serve stack, teacher forced (docs/experiments/kar-off-ab-5090.md section "Quality (a)"; the method of docs/quality-gate.md section 1 and 6).
# HOLDER JOB (the KAR arm inherits the sealed memfd; the GGUF arm does not need it: LELEKA_REPLAY_GGUF_PLE=1 binds the model without any archive).
# Both arms run the SAME test executable (rt-kar-off = the replay smoke of this branch), the same capture (quality-245k data/cap-both: five prompts of 45k-243k tokens, each with the recorded
# Original reply and the recorded port reply, 300 tokens) forced along the recorded text, top-16 log-probabilities of every row (LELEKA_TRACE_LOGPROBS=16), STATIC expert tier (adapt-every 0:
# placement independent of copy timing), shipped serve shape (prefix cache reply @ 8192). Each run has two twin arms (ship, shipb), so the A/A difference of one PLE source is the noise floor.
#   KQ_ARMS  which PLE sources, default "kar gguf"     KQ_OUT  result dir (default $K/runs/quality)    KQ_MAX_NEW  cap on the forced tokens per request (default: all recorded)
set -uo pipefail
K=/data/leleka-e2e/kar-off-ab
Q=/data/leleka-e2e/quality-245k
LOCK=/data/leleka-e2e/gpu.lock
OUT=${KQ_OUT:-$K/runs/quality}
BIN=${KQ_BIN:-$K/incoming/rt-kar-off}
A=$HOME/work/leleka/models/leleka-gates/assets
G=$HOME/work/gpu-runs
mkdir -p "$OUT"
exec > >(tee -a "$OUT/job-$(date -u +%H%M%S).log") 2>&1
( cd / && sha256sum --quiet -c "$Q/inputs/MANIFEST.sha256" ) || { echo "quality-245k MANIFEST.sha256 check failed"; exit 3; }
[ -x "$BIN" ] || { echo "missing $BIN"; exit 3; }
export LD_LIBRARY_PATH=$HOME/cuda-toolkits/cublas-12.9.1.4/lib:$HOME/cuda-toolkits/13.2.2/lib64:${LD_LIBRARY_PATH:-}
PF='!orig!fast!nocluster!store!qpf!gpool!mspan'
ARMS="ship=reply@8192/8192$PF,shipb=reply@8192/8192$PF"
unset LELEKA_SPEC LELEKA_SPEC_ADAPTIVE LELEKA_SPEC_SUFFIX LELEKA_SPEC_POLICY LELEKA_SERVE_DRAFT_AFTER_COMMIT LELEKA_PROMPT_EMBED_ALIAS LELEKA_VRAM_LEDGER LELEKA_DENSE_SLAB \
  LELEKA_FOOTPRINT_LEGACY LELEKA_SM120_ATTN_DAILY LELEKA_DRAFT_FUSED_COMMIT LELEKA_DRAFT_ROUND LELEKA_ROUTE_TAIL_SKIP LELEKA_REPLAY_GGUF_PLE
for src in ${KQ_ARMS:-kar gguf}; do
  O=$OUT/$src; mkdir -p "$O"
  [ -s "$O/port.full" ] && grep -aq "test result: ok" "$O/port.full" && { echo "arm $src already done: skipped"; continue; }
  DEFAULTS=(
    LELEKA_STRA169_KAR_PROVENANCE=$A/qwen-iq3-s-l2-v4.kar.provenance.json
    LELEKA_STRA169_IQ3S_SHARD0=$A/model/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
    LELEKA_STRA169_IQ3S_SHARD1=$A/model/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf
    LELEKA_STRA169_MTP_PACK=$A/data/mtp-rt LELEKA_STRA169_MTP_STAGING=$G/mtp-staging-own LELEKA_ORIGINAL_SERVE_BUDGET_GIB=30
    LELEKA_ORIGINAL_SERVE_EXPERT_PER_LAYER=yes LELEKA_ORIGINAL_SERVE_PCIE_FRAC=0.45
    LELEKA_SMOKE_PROMPT_CACHE=0 LELEKA_SERVE_PROFILE=1 LELEKA_GRAPH_EXEC_REUSE=off
    LELEKA_ORIGINAL_SERVE_EXPERT_PROFILE=/data/leleka-e2e/decode/assets/expert-profile-upstream.bin
    LELEKA_ORIGINAL_SERVE_RT_DIR=$A/data/mtp-rt
    LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS=auto LELEKA_CHAIN=all
    LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=0 LELEKA_ORIGINAL_SERVE_SEED=off
    LELEKA_SM120_ATTN_DAILY_MTP=1
    LELEKA_SPEC_STATS=1 LELEKA_SPEC_TRACE=1 LELEKA_BRINGUP_TRACE=1 LELEKA_PREFIX_TRACE=1 LELEKA_TRACE_PREFILL_R=1 LELEKA_TRACE_LOGPROBS=16
    LELEKA_ORIGINAL_SERVE_REPLAY=yes LELEKA_REPLAY_DIR=$Q/inputs/data/cap-both LELEKA_REPLAY_FORCE=1 "LELEKA_REPLAY_ARMS=$ARMS" LELEKA_REPLAY_PREFIX_MIB=6144
  )
  [ -z "${KQ_MAX_NEW:-}" ] || DEFAULTS+=(LELEKA_REPLAY_MAX_NEW=$KQ_MAX_NEW)
  [ "$src" = gguf ] && DEFAULTS+=(LELEKA_REPLAY_GGUF_PLE=1 LELEKA_ORIGINAL_SERVE_GGUF_PLE=1)
  got=0
  for _ in $(seq 1 4320); do
    if mkdir $LOCK 2>/dev/null; then echo "kar-off-quality $src $(date -u +%FT%TZ)" >$LOCK/owner; got=1; break; fi
    sleep 5
  done
  [ $got = 1 ] || { echo "GPU lock held by: $(cat $LOCK/owner 2>/dev/null)"; exit 3; }
  avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
  echo "=== arm $src arms=[$ARMS] MemAvailable GiB: $avail"
  if [ "$avail" -lt 55 ]; then echo "abort: less than 55 GiB available"; rm -f $LOCK/owner; rmdir $LOCK 2>/dev/null; exit 4; fi
  { date -u +%FT%TZ; uname -r; nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,power.limit --format=csv,noheader; sha256sum "$BIN"; wc -l <"$Q/inputs/MANIFEST.sha256"
    printf '%s\n' "${DEFAULTS[@]}" | sed 's/^/ENV /'; } >"$O/header.txt"
  echo "start $(date -u +%FT%TZ)"
  env "${DEFAULTS[@]}" nice -n 5 "$BIN" --ignored --exact --test-threads=1 --nocapture backend::original_serve_replay::original_serve_replay_smoke >"$O/port.full" 2>&1
  echo "rc=$? arm=$src"; date -u +%FT%TZ
  grep -a -E "^REPLAY #|REPLAY PASS|test result|panicked|FAILED|REPLAY-ARM" "$O/port.full" | cut -c1-230 | tail -30
  sha256sum "$O/port.full"
  rm -f $LOCK/owner; rmdir $LOCK 2>/dev/null
  sleep 15
done
echo "done"
