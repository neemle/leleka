#!/usr/bin/env bash
# CUPTI windows (request 29, 15 s) of the 5090 profile set (CP, control) and CP + each FFN-phase verify switch: WD down sub16 (D1), WH hits in combine (D2), WW wait M + rows (D3), WZ all three.
# The window job unsets the per-variant switches between variants, so the variants are independent (the S11/S9/U5a windows were cumulative before that fix).
unset SPD_VARIANTS SPD_CELLS SPD_OUT SPD_MAX SPD_TUNES SPD_BIN
export SPD_BIN=/data/leleka-e2e/spd-gap/bin-ffn-switches SPD_VARIANTS="CP.1 WD.1 WH.1 WW.1 WZ.1" SPD_MAX=30 SPD_CELLS=/data/leleka-e2e/codex-compare/runs/main/VANL/nestng-crm-r2 SPD_OUT=/data/leleka-e2e/spd-gap/runs/verify-ffn-d1-d2-d3-cupti-windows SPD_TRIG_AT=28 SPD_WIN_S=15
exec bash /data/leleka-e2e/spd-gap/tools/spd_ab_job_x.sh
