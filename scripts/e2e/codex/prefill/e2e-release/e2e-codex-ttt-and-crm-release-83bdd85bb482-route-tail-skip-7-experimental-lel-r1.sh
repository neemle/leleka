#!/usr/bin/env bash
# EXPERIMENTAL LOSSY quality gate of the route tail skip (LELEKA_ROUTE_TAIL_SKIP=7, MAX_CACHED=100) on the owner-default release 83bdd85bb482, repetition 1 of 3: ttt then nestng-crm in one block, real Codex CLI. Compare with the stored owner-default series (e2e-codex-ttt-and-crm-release-83bdd85bb482-owner-default: CRM decode 184.2, wall 539 s; ttt 181.7, 170.5 s) and the saved VAN/VANL cells (symlinked, never re-run). Nothing is enabled by default.
. /data/leleka-e2e/prefill-latency/tools/tail_skip_gate_common.sh
tail_skip_gate_run 1
