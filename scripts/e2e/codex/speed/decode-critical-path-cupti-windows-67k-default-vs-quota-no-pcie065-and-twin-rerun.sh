#!/usr/bin/env bash
# HOLDER JOB. Plan 6b step A (critical path of the decode round, docs/experiments/step-ledger.md, "Critical path of the verify graph").
# RERUN: the first run (…/decode-critical-path-cupti-windows-67k-default-vs-quota-no-pcie065-and-twin) never started an engine: release 02c784249a7e rejects LELEKA_SPEC_STATS in a profile engine_env (profile_limits.rs ENGINE_ENV_PREFIXES); spd_arm_guard.py make now keeps only allowed prefixes in the profile.
# 67k replay (cell nestng-crm-r2, 30 requests), release package 02c784249a7e (own package/state/prefix directories, SPD_TAG), arm profile per arm (SPD_ARM_PROFILE):
#   RP  final profile set, shipped placement (EXPERT_PER_LAYER=yes, PCIe share 0.45)      3 CUPTI windows per session (after requests 10, 19, 28)
#   RC  hex-finish candidate: EXPERT_PER_LAYER=no + LELEKA_ORIGINAL_SERVE_PCIE_FRAC=0.65  3 windows
#   RD  A/A twin of RC                                                                   3 windows
#   (the step-profile sessions SP/SC were dropped: experts/entries per layer-window come from the pool-layer trace, hex-finish's PT block for the candidate
#   and decode-pool-layer-trace-67k-default-placement-release-0ac612d2df74 for the shipped placement)
# Report: critical_path_report.py extract TRACE LABEL (per window) + report FILES (host wait, mixer/FFN phases, layers not host-bound, per layer index).
unset SPD_VARIANTS SPD_CELLS SPD_OUT SPD_MAX SPD_TUNES SPD_BIN SPD_TAG SPD_TRIG_LINES SPD_ARM_PROFILE
export SPD_TAG=02c784249a7e SPD_ARM_PROFILE=1 SPD_TRIG_LINES="10 19 28" SPD_MAX=30
export SPD_VARIANTS="RP.1 RC.1 RD.1 RP.2 RC.2 RD.2"
export SPD_CELLS=/data/leleka-e2e/codex-compare/runs/main/VANL/nestng-crm-r2
export SPD_OUT=/data/leleka-e2e/spd-gap/runs/decode-critical-path-cupti-windows-67k-default-vs-quota-no-pcie065-and-twin-rerun
exec bash /data/leleka-e2e/spd-gap/tools/spd_ab_job_y.sh
