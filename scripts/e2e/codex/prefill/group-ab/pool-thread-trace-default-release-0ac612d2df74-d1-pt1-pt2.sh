#!/usr/bin/env bash
# Pool thread trace (stage 6b, CPU leg tail): release 0ac612d2df74 = 83bdd85bb482 (owner default quota=no + PCIe 0.65) + LELEKA_POOL_TIMING=layers (per-phase thread timers, `pool-layer` lines).
# D = shipped default (control for the tracing overhead), PT = D + trace. Replay of VANL/nestng-crm-r2, 30 requests per block. Read the result with scripts/e2e/codex/prefill/pool_layer_report.py <block>/engine.log.
export PF_PKG=/data/leleka-e2e/prefill-latency/pkg-0ac612d2df74 PF_RELEASE_TAG=0ac612d2df74
export PF_STATE=/data/leleka-e2e/prefill-latency/state-0ac612d2df74 PF_PREFIX=/data/leleka-e2e/prefill-latency/prefix-0ac612d2df74
export PF_VARIANTS="D.1 PT.1 PT.2" PF_MAX=30
export PF_OUT=/data/leleka-e2e/prefill-latency/runs/pool-thread-trace-default-release-0ac612d2df74-d1-pt1-pt2
exec bash /data/leleka-e2e/prefill-latency/tools/pf_ab_job_q.sh
