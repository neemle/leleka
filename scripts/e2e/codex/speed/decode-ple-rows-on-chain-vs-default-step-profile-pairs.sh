#!/usr/bin/env bash
# HOLDER JOB. Plan 6c sectional delta of LELEKA_PLE_ON_CHAIN: the host spans of the decode round (`DBG profile request` lines: window.ple, draft.finish, ple.ahead,
# ple.ahead_hit, round.verify_commit, round.finish) of the default (DP) against the switch on (WP), 67k replay (nestng-crm-r2, 30 requests), order DP WP WP DP DP WP (two blocks of
# each arm in swapped order so that drift cancels), ONE build for all arms (the branch's release package, switch off in the code). Arm guard: WP must print the ple-on-chain mode
# line, DP must not.
unset PF_VARIANTS PF_CELLS PF_OUT PF_MAX PF_CLIENT PF_RELEASE_TAG PF_STATE PF_PREFIX PF_PKG PF_TARBALL HR_TRIG_LINES
export PF_TARBALL_SHA256=6b09953317328ee76db3729fae7d4ce5332a30b24be103781a1d98c52bd08b77
export PF_PKG=/data/leleka-e2e/prefill-latency/host-round/pkg-5ca83a261e3a PF_RELEASE_TAG=5ca83a261e3a
export PF_TARBALL=/data/leleka-e2e/prefill-latency/host-round/release/leleka-0.1.0-5ca83a261e3a-linux-x86_64.tar.xz
export PF_STATE=/data/leleka-e2e/prefill-latency/host-round/state-5ca83a261e3a PF_PREFIX=/data/leleka-e2e/prefill-latency/host-round/prefix-5ca83a261e3a
export PF_VARIANTS="DP.1 WP.1 WP.2 DP.2 DP.3 WP.3" PF_MAX=30
export PF_CELLS=/data/leleka-e2e/codex-compare/runs/main/VANL/nestng-crm-r2
export PF_OUT=/data/leleka-e2e/prefill-latency/runs/decode-ple-rows-on-chain-vs-default-step-profile-pairs
exec bash /data/leleka-e2e/prefill-latency/tools/host_round_ab_job.sh
