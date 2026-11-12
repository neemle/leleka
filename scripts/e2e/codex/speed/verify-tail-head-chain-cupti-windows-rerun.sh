#!/usr/bin/env bash
# RERUN 2026-11-12: the first run's arms were all refused by a faulty A/A guard (it looked for the engine-log switch line at ready, which appears with the first request); guard fixed, no data from the first run.
# CUPTI windows (request 29, 15 s) of the final 5090 profile set (QP, control) and + LELEKA_SM120_HEAD_CHAIN_BATCH (QT, ledger R8: the 6T tail launches batched to 6). Binary bin-tail.
# Look at: tail launch count 6T+4 -> 10, mtp_full_gr_norm / mmvf256 / mmvf160 / pre_final -> 0 in the tail, new leleka_verify_final_write_rows / head_norm_rows / head_pre_final_rows; time from the last add_hits end to head_quant start per T.
# A/A control: PH (twin of PG) / QQ (twin of QP) run under the same conditions; the report compares the twin with its control as well as the variants with it.
unset SPD_VARIANTS SPD_CELLS SPD_OUT SPD_MAX SPD_TUNES SPD_BIN
export SPD_BIN=/data/leleka-e2e/spd-gap/bin-tail SPD_VARIANTS="QP.1 QT.1 QQ.1" SPD_MAX=30 SPD_CELLS=/data/leleka-e2e/codex-compare/runs/main/VANL/nestng-crm-r2 SPD_OUT=/data/leleka-e2e/spd-gap/runs/verify-tail-head-chain-cupti-windows-rerun SPD_TRIG_AT=28 SPD_WIN_S=15
exec bash /data/leleka-e2e/spd-gap/tools/spd_ab_job_x.sh
