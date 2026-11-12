#!/usr/bin/env bash
# HOLDER JOB. Plan 6c, tier-swap wait (placement class, needs the control-relative gate before any default): the host spans and ms/round of
#   DP  the default (adapt every 4 rounds, up to 96 swaps: 3.3 ms of copy time in one burst, 1.4 ms of it outlives the draft chain)
#   TP  adapt every 2 rounds, up to 48 swaps (the same swap throughput per round in bursts of 1.6 ms that fit under the chain)
#   TWP adapt every 2 rounds, up to 96 swaps (twice the throughput: the PW arm of the 2026-11-12 slots/adapt A/B, re-measured on the owner default placement)
# 67k replay (nestng-crm-r2, 30 requests), profile on in every arm (round.apply_pending = the swap wait, round.T and round.acc for tokens per round), ONE build, order
# DP TP TWP TP DP TWP DP TWP TP (three blocks of each arm, orders rotated). Arm guard: the `expert tier adaptation` line must show the arm's setting.
unset PF_VARIANTS PF_CELLS PF_OUT PF_MAX PF_CLIENT PF_RELEASE_TAG PF_STATE PF_PREFIX PF_PKG PF_TARBALL HR_TRIG_LINES
export PF_PKG=/data/leleka-e2e/prefill-latency/host-round/pkg-22d9689e73cd PF_RELEASE_TAG=22d9689e73cd
export PF_TARBALL=/data/leleka-e2e/prefill-latency/host-round/release/leleka-0.1.0-22d9689e73cd-linux-x86_64.tar.xz
export PF_STATE=/data/leleka-e2e/prefill-latency/host-round/state-22d9689e73cd PF_PREFIX=/data/leleka-e2e/prefill-latency/host-round/prefix-22d9689e73cd
export PF_VARIANTS="DP.1 TP.1 TWP.1 TP.2 DP.2 TWP.2 DP.3 TWP.3 TP.3" PF_MAX=30
export PF_CELLS=/data/leleka-e2e/codex-compare/runs/main/VANL/nestng-crm-r2
export PF_OUT=/data/leleka-e2e/prefill-latency/runs/decode-tier-swap-bursts-every2-swaps48-vs-default-step-profile-pairs
exec bash /data/leleka-e2e/prefill-latency/tools/host_round_ab_job.sh
