#!/usr/bin/env bash
# Group A/B at the end of the stage (owner rule 2026-11-10, n = 5 pairs): PB = the 5090 profile set before the QSA prelude, the fused commit and the combine vec4;
# PN = the profile set as the profiles carry it now (+ prelude, fused commit, combine vec4). Same binary bin-ffn-switches (D1-D3 off in both). Re-measures the decode step of R1 after the stage.
# First 30 requests of VANL nestng-crm-r2, floor profile, order ABBA-like to cancel drift. Report: ab_report.py RUN_DIR PB PN.
unset SPD_VARIANTS SPD_CELLS SPD_OUT SPD_MAX SPD_TUNES SPD_BIN
export SPD_BIN=/data/leleka-e2e/spd-gap/bin-ffn-switches SPD_VARIANTS="PB.1 PN.1 PN.2 PB.2 PB.3 PN.3 PN.4 PB.4 PB.5 PN.5" SPD_MAX=30 SPD_CELLS=/data/leleka-e2e/codex-compare/runs/main/VANL/nestng-crm-r2 SPD_OUT=/data/leleka-e2e/spd-gap/runs/decode-stage-group-ab-profile-set-pb-vs-pn
exec bash /data/leleka-e2e/spd-gap/tools/spd_ab_job_x.sh
