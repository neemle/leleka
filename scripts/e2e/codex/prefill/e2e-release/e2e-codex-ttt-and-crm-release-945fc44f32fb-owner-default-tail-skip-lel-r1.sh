#!/usr/bin/env bash
# CONFIRMATION of the owner decision 2026-11-13 (lossy route tail skip ON by default in the 5090 profiles), repetition 1 of 3: ttt then nestng-crm in one block, real Codex CLI, the DEFAULT profile of the package built from main 945fc44f32fb (CPU kernel 0c48c823e + tail skip default + PCIe 0.65), NO shell exports. Compare with the gate series (tail skip exported: CRM decode 211.0, ttt 202.6) and the stored baselines (VANL 202.1 / 462 s, VAN 221.4 / 434 s; ttt VANL 202 / 137, VAN 226 / 99). Saved vanilla cells are symlinked and never re-run.
. /data/leleka-e2e/prefill-latency/tools/tail_skip_default_common.sh
tsd_run 1
