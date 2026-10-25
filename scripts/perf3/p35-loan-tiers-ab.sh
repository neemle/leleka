# claude/perf3 task 2: the prompt loan ladder against the full-capacity loan, same chunk 8192 / grid 8192, the live CRM session 9e3 (first 24 requests, teacher forced), arms T N N T inside one
# process (T = ladder, N = `!notiers`: every chunk borrows the full 1.9 GB loan and refills it). Tier = the live one (auto-sized per-layer cache, adaptation and seed at their defaults).
export BIN=$HOME/work/leleka-perf3/bin/rt-a7
export LELEKA_BRINGUP_TRACE=1
source ~/work/ttft-jobs/ttft-common.sh
export LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS=auto
run_ttft loan-tiers-ab original_serve_replay::original_serve_replay_smoke LELEKA_REPLAY_DIR=$CAP/9e3-crm-tail-reply LELEKA_REPLAY_COUNT=${COUNT:-24} LELEKA_REPLAY_PREFIX_MIB=20000 \
  LELEKA_PREFIX_TRACE=1 \
  LELEKA_REPLAY_ARMS=T1=reply@8192!tiers,N1=reply@8192!notiers,N2=reply@8192!notiers,T2=reply@8192!tiers LELEKA_REPLAY_FORCE=1
date -u +%FT%TZ
