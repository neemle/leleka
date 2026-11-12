#!/usr/bin/env bash
# Dry run of the A/A guard of spd_ab_job.sh (2026-11-12, after the first guard refused every arm of three runs): ONE short arm of the final profile set, 3 requests.
# Pass: no "NOT VALID"/"INVALID" in the job log, aa-guard-env.txt and aa-guard.txt say "A/A guard: ok", effective-switches.txt holds the switch line.
unset SPD_VARIANTS SPD_CELLS SPD_OUT SPD_MAX SPD_TUNES SPD_BIN
export SPD_BIN=/data/leleka-e2e/spd-gap/bin-pcie-auto SPD_VARIANTS="PG.1" SPD_MAX=3 SPD_CELLS=/data/leleka-e2e/codex-compare/runs/main/VANL/nestng-crm-r2 SPD_OUT=/data/leleka-e2e/spd-gap/runs/decode-aa-guard-dry-run
exec bash /data/leleka-e2e/spd-gap/tools/spd_ab_job_x.sh
