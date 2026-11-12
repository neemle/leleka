#!/usr/bin/env bash
# CPU-only: index and side-by-side report of the bisect cells (LEL new, VAN/VANL saved)
set -u
C=/data/leleka-e2e/codex-compare; R=/data/leleka-e2e/prefill-latency/runs/e2e-codex-crm-stage-set-off
python3 -I $C/delta/index.py $R > $R/index.out 2>&1
python3 -I $C/tools/cmp_report.py $R > $R/report.out 2>&1
tail -40 $R/report.out
