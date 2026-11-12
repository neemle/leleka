#!/usr/bin/env bash
# ring prefetch (LELEKA_PREFILL_RING_PREFETCH=1, K 150, window 8, context-wide drains) against the shipped default, release 02c784249a7e ("256k" configuration), 5 pairs + A/A twin x3.
# Identity is already proved (R hashes 31/31 equal for PE and PED, 0 RING-REFUSE, job prefill-ring-prefetch-slot-wrap-fixed-identity-and-profile); this decides latency: pf_ms by tail class, decode as the control.
# AD = base with the driver-error trace flag, RP = prefetch on, ADT = A/A twin of AD. The guard needs RING-PREFETCH lines in RP and none in AD/ADT, and no RING-REFUSE.
export PF_PKG=/data/leleka-e2e/codex-compare/ours-pkg-02c784249a7e PF_RELEASE_TAG=02c784249a7e
export PF_STATE=/data/leleka-e2e/prefill-latency/state-02c784249a7e PF_PREFIX=/data/leleka-e2e/prefill-latency/prefix-02c784249a7e
export PF_VARIANTS="AD.1 RP.1 ADT.1 RP.2 AD.2 ADT.2 AD.3 RP.3 ADT.3 RP.4 AD.4 AD.5 RP.5" PF_MAX=30
export PF_OUT=/data/leleka-e2e/prefill-latency/runs/prefill-ring-prefetch-vs-default-release-group-ab-5-pairs
exec bash /data/leleka-e2e/prefill-latency/tools/pf_ab_job_q.sh
