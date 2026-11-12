#!/usr/bin/env bash
# A/A control for decode-slots-and-adapt-every-group-ab-pg-vs-ps-pw-rerun (that run started before the twin PH existed): PG against its twin PH, n = 3 pairs, same binary bin-pcie-auto, same cell, same 30 requests.
# Expect: no difference beyond the noise floor (decode tok/s +-1 %, ms/round +-?); report: ab_report.py RUN_DIR PG PH.
unset SPD_VARIANTS SPD_CELLS SPD_OUT SPD_MAX SPD_TUNES SPD_BIN
export SPD_BIN=/data/leleka-e2e/spd-gap/bin-pcie-auto SPD_VARIANTS="PG.1 PH.1 PH.2 PG.2 PG.3 PH.3" SPD_MAX=30 SPD_CELLS=/data/leleka-e2e/codex-compare/runs/main/VANL/nestng-crm-r2 SPD_OUT=/data/leleka-e2e/spd-gap/runs/decode-slots-aa-control-pg-vs-ph
exec bash /data/leleka-e2e/spd-gap/tools/spd_ab_job_x.sh
