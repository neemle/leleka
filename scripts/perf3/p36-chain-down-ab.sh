# claude/perf3 task 3: the verify window with the tiled hyper-connection down projection (D, default) against the previous 8-row x all-tokens kernels (P = `!w8`) inside one process:
# the live CRM session 9e3 (first 24 requests, teacher forced), arms D P P D, chain kernels = the profile's (LELEKA_CHAIN=all), static tier (ADAPT_EVERY=0, SEED=off) so that the arms do
# bit-identical work: the same rounds, tokens per round and agreement are the identity check; the per-round window time (round.run_window / window.verifier of the serve profile) is the metric.
export BIN=$HOME/work/leleka-perf3/bin/rt-a6
export LELEKA_BRINGUP_TRACE=1
source ~/work/ttft-jobs/ttft-common.sh
export LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS=auto LELEKA_CHAIN=all
run_ttft chain-down-ab original_serve_replay::original_serve_replay_smoke LELEKA_REPLAY_DIR=$CAP/9e3-crm-tail-reply LELEKA_REPLAY_COUNT=${COUNT:-24} LELEKA_REPLAY_PREFIX_MIB=20000 \
  LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=0 LELEKA_ORIGINAL_SERVE_SEED=off LELEKA_PREFIX_TRACE=1 \
  LELEKA_REPLAY_ARMS=D1=reply@2048,P1=reply@2048!w8,P2=reply@2048!w8,D2=reply@2048 LELEKA_REPLAY_FORCE=1
date -u +%FT%TZ
