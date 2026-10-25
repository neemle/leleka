# claude/perf3 task 2: bit identity of the prompt loan ladder. The first 24 requests of the live CRM session 9e3 (teacher forced), chunk 8192 / grid 8192, on a stack whose chunks all borrow the full loan
# (N = !notiers) and on one with the ladder (T): LELEKA_TRACE_PREFILL_R=1 prints the FNV-1a hash of every row of every chunk's final residual R (compare the two PREFILL-R sequences in
# ~/work/leleka-ttft-runs/loan-tiers-id.full; the hash trace slows every chunk, the timings of this job are not comparable).
export BIN=$HOME/work/leleka-perf3/bin/rt-a7
export LELEKA_BRINGUP_TRACE=1
source ~/work/ttft-jobs/ttft-common.sh
export LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS=auto
run_ttft loan-tiers-id original_serve_replay::original_serve_replay_smoke LELEKA_REPLAY_DIR=$CAP/9e3-crm-tail-reply LELEKA_REPLAY_COUNT=24 LELEKA_REPLAY_PREFIX_MIB=20000 \
  LELEKA_PREFIX_TRACE=1 LELEKA_TRACE_PREFILL_R=1 LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=0 LELEKA_ORIGINAL_SERVE_SEED=off \
  LELEKA_REPLAY_ARMS=N=reply@8192!notiers,T=reply@8192!tiers LELEKA_REPLAY_FORCE=1
grep -E "PREFILL-R|REPLAY-ARM" $HOME/work/leleka-ttft-runs/loan-tiers-id.full | cut -c1-160
date -u +%FT%TZ
