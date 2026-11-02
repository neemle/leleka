#!/usr/bin/env bash
# window-policy screening: teacher-forced replay of the 256k-class capture night5-long-256k (5 requests, prompts 46k .. 243k tokens, the recorded reply decoded
# exactly, MAX_NEW forced tokens each), PRODUCTION decode shape (auto expert slots, seed off, adaptive tier swaps every 4 rounds, chain kernels, upstream ranked profile,
# prefix cache reply@8192, PCIe share 0.45), several window policies in ONE process on the SAME forced text (LELEKA_SPEC_ARMS), so the arms differ only in how they
# speculate: tokens per round, ms per round and decode tok/s of every arm come from identical work, rotated over the repetitions. HOLDER JOB (rnr5090).
#   RT_BIN   test binary directory name under /data/leleka-e2e/decode/dt   (required, e.g. rt-wp1)
#   ARMS     LELEKA_SPEC_ARMS list (required): fixed4@0.5,adaptive@0,adaptive@0.7,adaptive@0~step=0.3 ... ; arm 0 is also the warm-up pass (discarded)
#   REPS     repetitions of the arm list (default 4)      MAX_NEW  forced tokens per request (default 240)
#   CAPDIR   capture directory (default the night5-long-256k capture; /data/leleka-e2e/window-policy/capture/corpus245 = the 245k corpus session of the e2e A/B)
#   OUT      output directory (required)                   ENVX     extra KEY=VALUE words for the process (e.g. LELEKA_SM120_ATTN_DAILY_MTP=1)
# One model load; a pass is ~1 min with the prefix cache warm. Summary: windowpolicy-replay-summary.py.
set -uo pipefail
LOCK=/data/leleka-e2e/gpu.lock
D=/data/leleka-e2e/decode/dt
RT=${RT_BIN:?RT_BIN}; ARMS=${ARMS:?ARMS}; O=${OUT:?OUT}; REPS=${REPS:-4}; MAX_NEW=${MAX_NEW:-240}
mkdir -p "$O"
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
export LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS=auto LELEKA_CHAIN=all LELEKA_ORIGINAL_SERVE_SEED=off
unset LELEKA_SPEC LELEKA_SPEC_ADAPTIVE LELEKA_SPEC_SUFFIX LELEKA_ORIGINAL_SERVE_ADAPT_EVERY LELEKA_SERVE_DRAFT_AFTER_COMMIT LELEKA_PROMPT_EMBED_ALIAS LELEKA_VRAM_LEDGER LELEKA_DENSE_SLAB LELEKA_FOOTPRINT_LEGACY LELEKA_SM120_ATTN_DAILY_MTP LELEKA_DRAFT_FUSED_COMMIT LELEKA_DRAFT_ROUND
CAPDIR=${CAPDIR:-$CAP/night5-long-256k}
for f in "$D/$RT" "$CAPDIR" "$LELEKA_ORIGINAL_SERVE_EXPERT_PROFILE"; do [ -e "$f" ] || { echo "missing $f" >&2; exit 3; }; done
sha256sum "$D/$RT" "$LELEKA_ORIGINAL_SERVE_EXPERT_PROFILE" | tee "$O/inputs.sha256"
echo "arms=$ARMS reps=$REPS max_new=$MAX_NEW capdir=$CAPDIR envx=[${ENVX:-}]" | tee "$O/args.txt"
CAPDIR=${CAPDIR:-$CAP/night5-long-256k}
shape="reply@8192/8192!orig!fast!nocluster!store!qpf!gpool!mspan"
got=0
for i in $(seq 1 1080); do
  if mkdir $LOCK 2>/dev/null; then echo "window-policy replay $(date -u +%FT%TZ)" >$LOCK/owner; got=1; break; fi
  sleep 5
done
[ $got = 1 ] || { echo "GPU lock held by: $(cat $LOCK/owner 2>/dev/null)"; exit 3; }
avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); echo "MemAvailable GiB: $avail"
if [ "$avail" -lt 60 ]; then echo "abort: less than 60 GiB available"; rm -f $LOCK/owner; rmdir $LOCK; exit 4; fi
date -u +%FT%TZ
env ${ENVX:-LELEKA_X=1} LELEKA_ORIGINAL_SERVE_REPLAY=yes LELEKA_BRINGUP_TRACE=1 LELEKA_REPLAY_DIR=$CAPDIR LELEKA_PREFIX_TRACE=1 LELEKA_REPLAY_PREFIX_MIB=6000 \
  LELEKA_REPLAY_MAX_NEW=$MAX_NEW LELEKA_REPLAY_FORCE=1 LELEKA_REPLAY_ARMS="W=$shape" LELEKA_REPLAY_REPS=$REPS LELEKA_REPLAY_SPEC_MIN_P=0 \
  LELEKA_SPEC_ARMS="$ARMS" LELEKA_SPEC_STATS=1 LELEKA_SPEC_TRACE=1 \
  "$D/$RT" --ignored --exact --test-threads=1 --nocapture backend::original_serve_replay::original_serve_replay_smoke >"$O/replay.full" 2>&1
echo "rc=$?"; date -u +%FT%TZ
grep -a -E "^REPLAY PASS|test result|panicked|FAILED|expert cache [0-9]+ slots" "$O/replay.full" | cut -c1-240 | tail -40
rm -f $LOCK/owner; rmdir $LOCK 2>/dev/null
python3 -I "$(dirname "$0")/windowpolicy-replay-summary.py" "$O/replay.full" | tee "$O/SUMMARY.txt"
