#!/usr/bin/env bash
# Stage 6b step 3: pool thread trace (LELEKA_POOL_TIMING=layers) with the new CPU expert kernels (PTK, release bcbfa2c99422) against the base kernels (PTB, release c1f15db2fa99), same owner default
# profile, replay VANL/nestng-crm-r2 (30 requests). Report: scripts/e2e/codex/prefill/pool_layer_report.py <block>/engine.log; earlier numbers: docs/experiments/pool-thread-trace.md (release 0ac612d2df74).
( cd /data/leleka-e2e/prefill-latency/kernel-iq3s-register-indices && sha256sum --quiet -c MANIFEST.sha256 ) || { echo "kernel-iq3s inputs do not match MANIFEST.sha256" >&2; exit 3; }
export PF_ARMS="base new"
export PF_ARM_base_PKG=/data/leleka-e2e/prefill-latency/kernel-iq3s-register-indices/pkg-base PF_ARM_base_TAG=c1f15db2fa99 PF_ARM_base_STATE=/data/leleka-e2e/prefill-latency/kernel-iq3s-register-indices/state-base PF_ARM_base_PREFIX=/data/leleka-e2e/prefill-latency/kernel-iq3s-register-indices/prefix-base
export PF_ARM_new_PKG=/data/leleka-e2e/prefill-latency/kernel-iq3s-register-indices/pkg-new PF_ARM_new_TAG=bcbfa2c99422 PF_ARM_new_STATE=/data/leleka-e2e/prefill-latency/kernel-iq3s-register-indices/state-new PF_ARM_new_PREFIX=/data/leleka-e2e/prefill-latency/kernel-iq3s-register-indices/prefix-new
export PF_ARM_OF_PTB=base PF_ARM_OF_PTK=new
export PF_VARIANTS="PTB.1 PTK.1 PTK.2 PTB.2" PF_MAX=30
export PF_OUT=/data/leleka-e2e/prefill-latency/runs/cpu-expert-kernel-register-indices-pool-thread-trace-base-vs-new
exec bash /data/leleka-e2e/prefill-latency/kernel-iq3s-register-indices/tools/pf_ab_job_q.sh
