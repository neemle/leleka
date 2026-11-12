#!/usr/bin/env bash
# Owner rule: real work is 256k. Group A/B of the candidate quota=no + PCIe 0.65 (QN) against the old default (A) at the 243k context: the recorded real Codex session
# fixbug-ledger-r3 of the 256k VRAM-floor run (39 requests, prompts 177-243k tokens, nothing fed back), release 02c784249a7e (old default in its profile, so A/QN are real arms),
# 5 pairs + A/A twin x3, arm guard on meta: config. Pass for the claim "the +8.2 % holds": decode CI of QN-A above zero and above the A/A floor, min free VRAM >= 315 MiB.
export PF_PKG=/data/leleka-e2e/codex-compare/ours-pkg-02c784249a7e PF_RELEASE_TAG=02c784249a7e
export PF_STATE=/data/leleka-e2e/prefill-latency/state-02c784249a7e PF_PREFIX=/data/leleka-e2e/prefill-latency/prefix-02c784249a7e
export PF_CELLS=/data/leleka-e2e/quality-245k/runs/memory-256k-codex-session-quota-no-pcie065-vram-floor/reply/fixbug-ledger-r3
export PF_VARIANTS="A.1 QN.1 AT.1 QN.2 A.2 AT.2 A.3 QN.3 AT.3 QN.4 A.4 A.5 QN.5" PF_MAX=39
export PF_OUT=/data/leleka-e2e/prefill-latency/runs/long-context-243k-quota-no-pcie065-vs-default-release-group-ab-5-pairs
exec bash /data/leleka-e2e/prefill-latency/tools/pf_ab_job_q.sh
