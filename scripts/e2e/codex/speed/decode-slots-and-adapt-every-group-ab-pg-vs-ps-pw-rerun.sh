#!/usr/bin/env bash
# RERUN 2026-11-12: the first run's arms were all refused by a faulty A/A guard (it looked for the engine-log switch line at ready, which appears with the first request); guard fixed, no data from the first run.
# Group A/B of two env-only tier levers against the final profile set PG (placement class, experiments 1 and 2 of docs/experiments/vram-hit-share-gap.md), n = 5 pairs each, one binary bin-pcie-auto (both switches off in it):
# PS = PG + LELEKA_PROMPT_EMBED_ALIAS=1 + LELEKA_ORIGINAL_SERVE_DECODE_RESERVE_MIB=130 (12,384 slots against 12,192; free VRAM at decode must stay >= 315 MiB: read DBG vram lines / status), PW = PG + LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=2.
# Report: ab_report.py RUN_DIR PG PS ; ab_report.py RUN_DIR PG PW ; plus `expert cache N slots` from each engine.log.
# A/A control: PH (twin of PG) / QQ (twin of QP) run under the same conditions; the report compares the twin with its control as well as the variants with it.
unset SPD_VARIANTS SPD_CELLS SPD_OUT SPD_MAX SPD_TUNES SPD_BIN
export SPD_BIN=/data/leleka-e2e/spd-gap/bin-pcie-auto SPD_VARIANTS="PG.1 PS.1 PW.1 PH.1 PW.2 PS.2 PG.2 PG.3 PS.3 PH.2 PW.3 PW.4 PS.4 PG.4 PH.3 PG.5 PS.5 PW.5" SPD_MAX=30 SPD_CELLS=/data/leleka-e2e/codex-compare/runs/main/VANL/nestng-crm-r2 SPD_OUT=/data/leleka-e2e/spd-gap/runs/decode-slots-and-adapt-every-group-ab-pg-vs-ps-pw-rerun
exec bash /data/leleka-e2e/spd-gap/tools/spd_ab_job_x.sh
