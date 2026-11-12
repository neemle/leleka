#!/usr/bin/env bash
# RERUN 2026-11-12: the first run's arms were all refused by a faulty A/A guard (it looked for the engine-log switch line at ready, which appears with the first request); guard fixed, no data from the first run.
# Group A/B at the end of the stage (owner rule 2026-11-10, n = 5 pairs): PB = the 5090 profile set before the QSA prelude, the fused commit and the combine vec4;
# PG = the final profile set of the stage as the profiles carry it (+ prelude, fused commit, combine vec4, down sub16, hits in combine). Same binary bin-ffn-switches (the switches come from the variant, not from a profile file). Re-measures the decode step of R1 after the whole stage: how many ms/round of the +1.98 are closed.
# First 30 requests of VANL nestng-crm-r2, floor profile, order ABBA-like to cancel drift. Report: ab_report.py RUN_DIR PB PG.
# A/A control: PH (twin of PG) / QQ (twin of QP) run under the same conditions; the report compares the twin with its control as well as the variants with it.
unset SPD_VARIANTS SPD_CELLS SPD_OUT SPD_MAX SPD_TUNES SPD_BIN
export SPD_BIN=/data/leleka-e2e/spd-gap/bin-ffn-switches SPD_VARIANTS="PB.1 PG.1 PH.1 PG.2 PB.2 PH.2 PB.3 PG.3 PH.3 PG.4 PB.4 PB.5 PG.5" SPD_MAX=30 SPD_CELLS=/data/leleka-e2e/codex-compare/runs/main/VANL/nestng-crm-r2 SPD_OUT=/data/leleka-e2e/spd-gap/runs/decode-stage-group-ab-profile-set-pb-vs-pg-rerun
exec bash /data/leleka-e2e/spd-gap/tools/spd_ab_job_x.sh
