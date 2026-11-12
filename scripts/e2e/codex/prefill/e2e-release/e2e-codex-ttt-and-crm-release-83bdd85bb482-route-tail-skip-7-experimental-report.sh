#!/usr/bin/env bash
# CPU-only: index, side-by-side report, tail-skip proof lines, and the acceptance of every new ttt/CRM cell AND of the stored owner-default LEL cells under BOTH accept.py versions (strict tasks/, relaxed reaccept-1/tasks/). Cells are not modified.
set -u
C=/data/leleka-e2e/codex-compare; T=/data/leleka-e2e/prefill-latency
R=$T/runs/e2e-codex-ttt-and-crm-release-83bdd85bb482-route-tail-skip-7-experimental
B=$T/runs/e2e-codex-ttt-and-crm-release-83bdd85bb482-owner-default
python3 -I $C/delta/index.py $R > $R/index.out 2>&1
python3 -I $C/tools/cmp_report.py $R > $R/report.out 2>&1
{ echo "# tail skip announced (smoke-mini warm-up slice of each block) and proof files"; grep -H "route tail skip" $R/LEL/smoke-mini-r10*/engine-slice.log 2>/dev/null | cut -c1-260; cat $R/tail-skip-proof-r*.txt $R/ABORT-* 2>/dev/null; cat $R/gate-start.txt; } > $R/tail-skip-proof.txt
export PATH=$(ls -d $C/toolchain/node-v*-linux-x64/bin | tail -1):$PATH NESTNG_NM_ROOT=$C/nm NG_CLI_ANALYTICS=false npm_config_cache=/tmp/cmp-npm-cache CI=1
python3 -I $T/tools/cmp_accept_both.py $R/_accept-both $R/LEL/ttt-r? $R/LEL/nestng-crm-r? $B/LEL/ttt-r? $B/LEL/nestng-crm-r? > $R/accept-both.txt 2>&1
tail -60 $R/report.out; cat $R/tail-skip-proof.txt; cat $R/accept-both.txt
