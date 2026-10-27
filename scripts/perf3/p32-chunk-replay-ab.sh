# claude/perf3 task 2: the live CRM session 9e3 (first 40 requests, its own prompts and replies, teacher forced) replayed on stacks of the shipped Codex shape with the prefill chunk
# 2048 (grid 2048) and 8192 (grid 8192), arms A B B A inside one process (a fresh stack per arm over the loaded model). Tier = the live one: auto-sized per-layer cache, 98x profile,
# 30 GiB budget, adaptation and seed at their defaults, prefix cache 20 GiB with the reply tail. Per request: TTFT, re-prefilled tokens, decode tok/s; per arm the weighted decode tok/s.
export BIN=$HOME/work/leleka-perf3/bin/rt-a3
export LELEKA_BRINGUP_TRACE=1
source ~/work/ttft-jobs/ttft-common.sh
export LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS=auto
run_ttft chunk-ab-9e3 original_serve_replay::original_serve_replay_smoke LELEKA_REPLAY_DIR=$CAP/9e3-crm-tail-reply LELEKA_REPLAY_COUNT=${COUNT:-40} LELEKA_REPLAY_PREFIX_MIB=20000 \
  LELEKA_PREFIX_TRACE=1 \
  LELEKA_REPLAY_ARMS=A1=reply@2048,B1=reply@8192,B2=reply@8192,A2=reply@2048 LELEKA_REPLAY_FORCE=1
date -u +%FT%TZ
