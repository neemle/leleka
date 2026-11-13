#!/usr/bin/env bash
# HOLDER JOB. Plan 6c, tier-swap bursts: can the swap throughput be raised without making the copies outlive the draft? T (every 2 rounds, 48 swaps) hides the wait but keeps the
# swap throughput of the default (24 swaps per round), TW (every 2, 96) doubles it and gives +0.46 points of VRAM share but keeps the wait. T1 = every round, 48 swaps: twice the throughput of T in
# bursts of the same 1.65 ms. Paired blocks without profile (D T T1), three blocks, orders rotated, ONE build (71354841ede0); arm guard: the `expert tier adaptation` line equals the arm.
unset PF_VARIANTS PF_CELLS PF_OUT PF_MAX PF_CLIENT PF_RELEASE_TAG PF_STATE PF_PREFIX PF_PKG PF_TARBALL HR_TRIG_LINES
export PF_PKG=/data/leleka-e2e/prefill-latency/host-round/pkg-71354841ede0 PF_RELEASE_TAG=71354841ede0
export PF_TARBALL=/data/leleka-e2e/prefill-latency/host-round/release/leleka-0.1.0-71354841ede0-linux-x86_64.tar.xz
export PF_STATE=/data/leleka-e2e/prefill-latency/host-round/state-71354841ede0 PF_PREFIX=/data/leleka-e2e/prefill-latency/host-round/prefix-71354841ede0
export PF_VARIANTS="D.1 T1.1 T.1 T.2 D.2 T1.2 T1.3 T.3 D.3" PF_MAX=30
export PF_CELLS=/data/leleka-e2e/codex-compare/runs/main/VANL/nestng-crm-r2
export PF_OUT=/data/leleka-e2e/prefill-latency/runs/decode-tier-swap-bursts-every1-swaps48-vs-every2-swaps48-vs-default-throughput-blocks
exec bash /data/leleka-e2e/prefill-latency/tools/host_round_ab_job.sh
