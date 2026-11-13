#!/usr/bin/env bash
# CPU-only: index, side-by-side report, proof lines (tail skip and tier bursts from the profile alone) and the acceptance of every new ttt/CRM cell under BOTH accept.py versions (strict tasks/, relaxed reaccept-1/tasks/), next to the gate series with the tail skip exported (83bdd85bb482), the stored owner-default cells and, when it ran, the tail-skip-default series of package 945fc44f32fb. Cells are not modified.
set -u
C=/data/leleka-e2e/codex-compare; T=/data/leleka-e2e/prefill-latency
TAG=26647522b115
R=$T/runs/e2e-codex-ttt-and-crm-release-$TAG-owner-default-tail-skip-and-tier-bursts
G=$T/runs/e2e-codex-ttt-and-crm-release-83bdd85bb482-route-tail-skip-7-experimental
B=$T/runs/e2e-codex-ttt-and-crm-release-83bdd85bb482-owner-default
P=$T/runs/e2e-codex-ttt-and-crm-release-945fc44f32fb-owner-default-tail-skip
python3 -I $C/delta/index.py $R > $R/index.out 2>&1
python3 -I $C/tools/cmp_report.py $R > $R/report.out 2>&1
{ echo "# proof lines (tail skip and tier bursts from the profile alone) and aborts"; cat $R/tier-bursts-default-proof-r*.txt $R/ABORT-* 2>/dev/null; cat $R/series-start.txt; } > $R/tier-bursts-default-proof.txt
export PATH=$(ls -d $C/toolchain/node-v*-linux-x64/bin | tail -1):$PATH NESTNG_NM_ROOT=$C/nm NG_CLI_ANALYTICS=false npm_config_cache=/tmp/cmp-npm-cache CI=1
python3 -I $T/tools/cmp_accept_both.py $R/_accept-both $R/LEL/ttt-r? $R/LEL/nestng-crm-r? $G/LEL/ttt-r? $G/LEL/nestng-crm-r? $B/LEL/ttt-r? $B/LEL/nestng-crm-r? $(ls -d $P/LEL/ttt-r? $P/LEL/nestng-crm-r? 2>/dev/null) > $R/accept-both.txt 2>&1
tail -60 $R/report.out; cat $R/tier-bursts-default-proof.txt; cat $R/accept-both.txt
