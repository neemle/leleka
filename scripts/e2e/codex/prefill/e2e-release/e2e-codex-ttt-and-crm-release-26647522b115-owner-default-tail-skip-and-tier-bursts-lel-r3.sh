#!/usr/bin/env bash
# CONFIRMATION of the owner decision 2026-11-13 (tier swap bursts ADAPT_EVERY=2 / ADAPT_SWAPS=48 ON by default in the 5090 profiles, on top of the lossy route tail skip, PLE rows on the chain, PCIe 0.65), repetition 3 of 3: ttt then nestng-crm in one block, real Codex CLI, the DEFAULT profile of the package built from main 26647522b115 (CPU kernel 0c48c823e + PCIe 0.65 + tail skip + PLE on chain + bursts), NO shell exports. Compare with the tail skip gate series (tail skip exported: CRM decode 211.0, ttt 202.6) and the stored baselines (VANL 202.1 / 462 s, VAN 221.4 / 434 s; ttt VANL 202 / 137, VAN 226 / 99). Saved vanilla cells are symlinked and never re-run.
. /data/leleka-e2e/prefill-latency/tools/tier_bursts_default_common.sh
tbd_run 3
