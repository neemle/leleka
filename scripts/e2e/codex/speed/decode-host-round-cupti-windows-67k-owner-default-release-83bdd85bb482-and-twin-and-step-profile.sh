#!/usr/bin/env bash
# HOLDER JOB. Plan 6c task 1: the per-round timeline of the CURRENT owner default (release 83bdd85bb482 = quota=no + PCIe share 0.65), from CUPTI windows and the
# product's own host spans. The earlier step A jobs (…-default-vs-quota-no-pcie065-and-twin and its rerun) never started an engine (profile engine_env key
# LELEKA_SPEC_STATS rejected), so no window of this default existed.
# 67k replay (cell nestng-crm-r2, 30 requests), pinned release package (PROVENANCE git_commit 83bdd85bb48226a41bcec6034d87e1ea6528b570, tarball sha256 3837a32b...,
# own state/prefix directories under prefill-latency):
#   DC.1  default, CUPTI windows over requests 11, 20, 29      DCT.1  A/A twin of DC.1      DP.1  default with the step profile (untraced host spans per request)
# Report: scripts/e2e/codex/speed/between_graphs_report.py on the windows; host spans from the `DBG profile request` lines of DP.1.
unset PF_VARIANTS PF_CELLS PF_OUT PF_MAX PF_CLIENT PF_RELEASE_TAG PF_STATE PF_PREFIX PF_PKG PF_TARBALL HR_TRIG_LINES
export PF_PKG=/data/leleka-e2e/codex-compare/ours-pkg-83bdd85bb482 PF_RELEASE_TAG=83bdd85bb482
export PF_TARBALL=/data/leleka-e2e/prefill-latency/release-s22/leleka-0.1.0-83bdd85bb482-linux-x86_64.tar.xz
export PF_STATE=/data/leleka-e2e/prefill-latency/state-83bdd85bb482 PF_PREFIX=/data/leleka-e2e/prefill-latency/prefix-83bdd85bb482
export PF_VARIANTS="DP.1 DC.1 DCT.1" PF_MAX=30
export PF_CELLS=/data/leleka-e2e/codex-compare/runs/main/VANL/nestng-crm-r2
export PF_OUT=/data/leleka-e2e/prefill-latency/runs/decode-host-round-cupti-windows-67k-owner-default-release-83bdd85bb482-and-twin-and-step-profile
exec bash /data/leleka-e2e/prefill-latency/tools/host_round_ab_job.sh
