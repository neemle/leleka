#!/usr/bin/env bash
# CPU-only: index and side-by-side report of the cells of ttt-and-crm-release-83bdd85bb482-owner-default-gguf-ple (LEL = GGUF PLE profile of the new release, VAN/VANL saved)
set -u
C=/data/leleka-e2e/codex-compare; R=/data/leleka-e2e/prefill-latency/runs/e2e-codex-ttt-and-crm-release-83bdd85bb482-owner-default-gguf-ple
python3 -I $C/delta/index.py $R > $R/index.out 2>&1
python3 -I $C/tools/cmp_report.py $R > $R/report.out 2>&1
tail -40 $R/report.out
