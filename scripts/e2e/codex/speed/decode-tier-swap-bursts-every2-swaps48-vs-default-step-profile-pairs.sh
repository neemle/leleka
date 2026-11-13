#!/usr/bin/env bash
# HOLDER JOB. Plan 6c, tier-swap wait (placement class, needs the control-relative gate before any default): the host spans and ms/round of
#   DP  the default (adapt every 4 rounds, up to 96 swaps: 3.3 ms of copy time in one burst, 1.4 ms of it outlives the draft chain)
#   TP  adapt every 2 rounds, up to 48 swaps (the same swap throughput per round in bursts of 1.6 ms that fit under the chain)
#   TWP adapt every 2 rounds, up to 96 swaps (twice the throughput: the PW arm of the 2026-11-12 slots/adapt A/B, re-measured on the owner default placement)
# 67k replay (nestng-crm-r2, 30 requests), ONE build (71354841ede0: the profile's cross-layer tier estimate is its own switch now, it no longer inflates the host time of an adaptation round).
# Block 1 with the step profile (DP TP TWP: round.apply_pending = the swap wait, draft.finish, round.T and round.acc), then three blocks of each arm without profile for the paired
# throughput A/B (D T TW, orders rotated: ms/round, tokens/round, decode tok/s, VRAM hit share from the engine's request events). Arm guard: the `expert tier adaptation` line must show the arm's setting.
unset PF_VARIANTS PF_CELLS PF_OUT PF_MAX PF_CLIENT PF_RELEASE_TAG PF_STATE PF_PREFIX PF_PKG PF_TARBALL HR_TRIG_LINES
export PF_PKG=/data/leleka-e2e/prefill-latency/host-round/pkg-71354841ede0 PF_RELEASE_TAG=71354841ede0
export PF_TARBALL=/data/leleka-e2e/prefill-latency/host-round/release/leleka-0.1.0-71354841ede0-linux-x86_64.tar.xz
export PF_STATE=/data/leleka-e2e/prefill-latency/host-round/state-71354841ede0 PF_PREFIX=/data/leleka-e2e/prefill-latency/host-round/prefix-71354841ede0
export PF_VARIANTS="DP.1 TP.1 TWP.1 D.1 T.1 TW.1 T.2 D.2 TW.2 TW.3 D.3 T.3" PF_MAX=30
export PF_CELLS=/data/leleka-e2e/codex-compare/runs/main/VANL/nestng-crm-r2
export PF_OUT=/data/leleka-e2e/prefill-latency/runs/decode-tier-swap-bursts-every2-swaps48-vs-default-step-profile-pairs
exec bash /data/leleka-e2e/prefill-latency/tools/host_round_ab_job.sh
