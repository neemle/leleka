#!/usr/bin/env bash
# Group A/B of the VANL PcieAuto share controller (LELEKA_ORIGINAL_SERVE_PCIE_AUTO=on, placement class, step of ledger V2/H) against the final profile set PG, n = 5 pairs, one binary bin-pcie-auto.
# First 30 requests of VANL nestng-crm-r2, floor profile. Report: ab_report.py RUN_DIR PG PA, plus the controller's update lines (stderr "PCIe share") from each PA engine.log for the settled share.
unset SPD_VARIANTS SPD_CELLS SPD_OUT SPD_MAX SPD_TUNES SPD_BIN
export SPD_BIN=/data/leleka-e2e/spd-gap/bin-pcie-auto SPD_VARIANTS="PG.1 PA.1 PA.2 PG.2 PG.3 PA.3 PA.4 PG.4 PG.5 PA.5" SPD_MAX=30 SPD_CELLS=/data/leleka-e2e/codex-compare/runs/main/VANL/nestng-crm-r2 SPD_OUT=/data/leleka-e2e/spd-gap/runs/decode-pcie-auto-group-ab-pg-vs-pa
exec bash /data/leleka-e2e/spd-gap/tools/spd_ab_job_x.sh
