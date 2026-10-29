# sourced by the 9a*-spec-*.sh holder jobs (claude/adaptive-spec); defines run_arms
export LD_LIBRARY_PATH=$HOME/cuda-toolkits/cublas-12.9.1.4/lib:$HOME/cuda-toolkits/13.2.2/lib64:${LD_LIBRARY_PATH:-}
A=/home/para/work/leleka/models/leleka-gates/assets
G=$HOME/work/gpu-runs
mkdir -p $G/mtp-staging-own; chmod 700 $G/mtp-staging-own
export LELEKA_STRA169_KAR_PROVENANCE=$A/qwen-iq3-s-l2-v4.kar.provenance.json
export LELEKA_STRA169_IQ3S_SHARD0=$A/model/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
export LELEKA_STRA169_IQ3S_SHARD1=$A/model/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf
export LELEKA_STRA169_MTP_PACK=$A/data/mtp-rt LELEKA_STRA169_MTP_STAGING=$G/mtp-staging-own LELEKA_ORIGINAL_SERVE_BUDGET_GIB=30
export LELEKA_ORIGINAL_SERVE_EXPERT_PER_LAYER=yes LELEKA_ORIGINAL_SERVE_PCIE_FRAC=0.55
export LELEKA_SMOKE_PROMPT_CACHE=0 LELEKA_SERVE_PROFILE=1 LELEKA_GRAPH_EXEC_REUSE=off
PH=$G/baseline/profile.bin
BIN=${BIN:-$HOME/work/leleka-spec-bin/sp1}
cd $HOME/work/leleka-spec-bin
FILTER='^MEMINFO|^DBG vram|^DBG mtp|^DBG (corpus|timing|profile request|tier request|verify-profile|spec-stats|spec-trace)|smoke: greedy|smoke: sampled|smoke: short|expert cache|cpu expert pool|test result|panicked|FAILED|leleka-serve'
mem_check() { avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); echo "MemAvailable GiB: $avail"; [ "$avail" -ge 15 ]; }
# run_arms LABEL ARMS REPEAT MAX_NEW PROMPTS [ENV=V ...]: one model load, the prompts of PROMPTS (chat turns, @file: lines allowed) each served REPEAT
# times, pass p of prompt i by arm (p+i) mod |ARMS|; static tier unless the caller sets ADAPT_EVERY
run_arms() {
  local label=$1 arms=$2 repeat=$3 max_new=$4 prompts=$5; shift 5
  mem_check || { echo "abort $label: memory"; return; }
  echo "=== spec $label: arms=$arms repeat=$repeat max_new=$max_new prompts=$prompts $*"; date -u +%FT%TZ
  env LELEKA_ORIGINAL_SERVE_SMOKE=yes LELEKA_SMOKE_PROMPTS=$prompts LELEKA_SMOKE_MAX_NEW=$max_new LELEKA_SMOKE_MIN_P=0.5 LELEKA_SMOKE_REPEAT=$repeat LELEKA_SMOKE_CHAT=1 \
    LELEKA_SMOKE_MAX_CONTEXT=${MAXCTX:-4096} LELEKA_SPEC_ARMS=$arms LELEKA_SPEC_STATS=1 LELEKA_SPEC_TRACE=${TRACE:-1} \
    LELEKA_ORIGINAL_SERVE_EXPERT_PROFILE=${PROFILE:-$PH} "$@" \
    $BIN --ignored --test-threads=1 --nocapture original_serve_smoke_prompt_decode 2>&1 | grep -E "$FILTER"
  echo "rc=${PIPESTATUS[0]} spec=$label"; date -u +%FT%TZ
}
date -u +%FT%TZ; uname -r; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; sha256sum $BIN
LONGFILTER='^MEMINFO|^DBG vram|^DBG (profile request|spec-stats|spec-trace)|long-smoke (prompt tokens|prefill|result|output)|expert cache|cpu expert pool|test result|panicked|FAILED|leleka-serve'
# run_long LABEL ARMS TOKENS REPEAT MAX_NEW [ENV=V ...]: the long-context smoke (code filler from long-code.txt, a question that makes the model re-emit it),
# pass p served by arm p mod |ARMS|; every pass reads the whole prompt (no cache)
run_long() {
  local label=$1 arms=$2 tokens=$3 repeat=$4 max_new=$5; shift 5
  mem_check || { echo "abort $label: memory"; return; }
  echo "=== spec-long $label: arms=$arms tokens=$tokens repeat=$repeat max_new=$max_new $*"; date -u +%FT%TZ
  env LELEKA_ORIGINAL_SERVE_LONG_SMOKE=yes LELEKA_ORIGINAL_SERVE_MAX_CONTEXT=262144 LELEKA_ORIGINAL_SERVE_CAPACITY=8192 LELEKA_ORIGINAL_SERVE_KV_RESIDENT=20480 \
    LELEKA_ORIGINAL_SERVE_LONG_TOKENS=$tokens LELEKA_ORIGINAL_SERVE_LONG_MAX_NEW=$max_new LELEKA_ORIGINAL_SERVE_LONG_REPEAT=$repeat \
    LELEKA_ORIGINAL_SERVE_LONG_TEXT_FILE=$G/long-code.txt \
    "LELEKA_ORIGINAL_SERVE_LONG_QUESTION=

End of the source files. Task: reprint the file leleka-runtime/src/qwen_forward/original_serve_config.rs from the beginning, exactly as it appears above, without comments from you." \
    LELEKA_SMOKE_MIN_P=0.5 LELEKA_SPEC_ARMS=$arms LELEKA_SPEC_STATS=1 LELEKA_SPEC_TRACE=${TRACE:-0} \
    LELEKA_ORIGINAL_SERVE_EXPERT_PROFILE=${PROFILE:-$PH} "$@" \
    $BIN --ignored --test-threads=1 --nocapture original_serve_long_context_streamed_kv_smoke 2>&1 | grep -E "$LONGFILTER"
  echo "rc=${PIPESTATUS[0]} spec-long=$label"; date -u +%FT%TZ
}
REPLAYFILTER='^REPLAY|^DBG spec-(stats|trace)|^DBG tier request|test result|panicked|FAILED|leleka-serve expert cache'
# run_replay LABEL DIR ARMS REPS FIRST COUNT [ENV=V ...]: replay of a captured agent session (teacher forced: every arm decodes the recorded text),
# one warm-up pass then REPS x |ARMS| passes (arm labels may pin the request floor: fixed4@0). Tier from the caller's environment.
run_replay() {
  local label=$1 dir=$2 arms=$3 reps=$4 first=$5 count=$6; shift 6
  mem_check || { echo "abort $label: memory"; return; }
  echo "=== spec-replay $label: dir=$dir arms=$arms reps=$reps first=$first count=$count $*"; date -u +%FT%TZ
  env LELEKA_ORIGINAL_SERVE_REPLAY=yes LELEKA_REPLAY_DIR=$dir LELEKA_REPLAY_FIRST=$first LELEKA_REPLAY_COUNT=$count LELEKA_REPLAY_REPS=$reps LELEKA_REPLAY_FORCE=1 \
    LELEKA_REPLAY_SPEC_MIN_P=0 LELEKA_SPEC_ARMS=$arms LELEKA_SPEC_STATS=1 LELEKA_SPEC_TRACE=${TRACE:-0} LELEKA_SERVE_PROFILE=0 \
    LELEKA_ORIGINAL_SERVE_EXPERT_PROFILE=${PROFILE:-$PH} "$@" \
    $BIN --ignored --test-threads=1 --nocapture original_serve_replay_smoke 2>&1 | grep -E "$REPLAYFILTER"
  echo "rc=${PIPESTATUS[0]} spec-replay=$label"; date -u +%FT%TZ
}
