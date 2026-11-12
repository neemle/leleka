#!/usr/bin/env bash
# HOLDER JOB. Plan 6b step A (critical path of the decode round, docs/experiments/step-ledger.md, "Critical path of the verify graph").
# 67k replay (cell nestng-crm-r2, 30 requests), release package 02c784249a7e (own package/state/prefix directories, SPD_TAG), arm profile per arm (SPD_ARM_PROFILE):
#   RP  final profile set, shipped placement (EXPERT_PER_LAYER=yes, PCIe share 0.45)      3 CUPTI windows per session (after requests 10, 19, 28)
#   RC  hex-finish candidate: EXPERT_PER_LAYER=no + LELEKA_ORIGINAL_SERVE_PCIE_FRAC=0.65  3 windows
#   RD  A/A twin of RC                                                                   3 windows
#   SP / SC  the shipped placement / the candidate with the step profile on (LELEKA_SERVE_PROFILE, STRATA_VERIFY_PROFILE), no CUPTI window: experts,
#            pcie_experts, entries per window from the `DBG tier request` lines (CPU experts per layer-window, vanilla: 1.65 CPU, 0.48 PCIe)
# Report: critical_path_report.py extract TRACE LABEL (per window) + report FILES (host wait, mixer/FFN phases, layers not host-bound, per layer index).
unset SPD_VARIANTS SPD_CELLS SPD_OUT SPD_MAX SPD_TUNES SPD_BIN SPD_TAG SPD_TRIG_LINES SPD_ARM_PROFILE
export SPD_TAG=02c784249a7e SPD_ARM_PROFILE=1 SPD_TRIG_LINES="10 19 28" SPD_MAX=30
export SPD_VARIANTS="SP.1 RP.1 RC.1 RD.1 SC.1 RP.2 RC.2 RD.2"
export SPD_CELLS=/data/leleka-e2e/codex-compare/runs/main/VANL/nestng-crm-r2
export SPD_OUT=/data/leleka-e2e/spd-gap/runs/decode-critical-path-cupti-windows-67k-default-vs-quota-no-pcie065-and-twin
exec bash /data/leleka-e2e/spd-gap/tools/spd_ab_job_y.sh
