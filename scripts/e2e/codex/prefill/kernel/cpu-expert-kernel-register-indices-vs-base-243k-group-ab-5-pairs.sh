#!/usr/bin/env bash
# Stage 6b step 3: paired group A/B of the CPU expert kernels (commit 0c48c823e): release c1f15db2fa99 = main with the kernel commit reverted (B, base) against bcbfa2c99422 = main (K, new),
# both with the owner default profile (quota=no + PCIe 0.65). The 243k Codex session fixbug-ledger-r3 (39 requests, prompts 177-243k, nothing fed back), 5 pairs + A/A twin of the base x3.
# Gate (owner 2026-11-12): identity bitwise AND decode K-B no worse than -0.5 % (the larger of that and the A/A floor).
( cd /data/leleka-e2e/prefill-latency/kernel-iq3s-register-indices && sha256sum --quiet -c MANIFEST.sha256 ) || { echo "kernel-iq3s inputs do not match MANIFEST.sha256" >&2; exit 3; }
export PF_ARMS="base new"
export PF_ARM_base_PKG=/data/leleka-e2e/prefill-latency/kernel-iq3s-register-indices/pkg-base PF_ARM_base_TAG=c1f15db2fa99 PF_ARM_base_STATE=/data/leleka-e2e/prefill-latency/kernel-iq3s-register-indices/state-base PF_ARM_base_PREFIX=/data/leleka-e2e/prefill-latency/kernel-iq3s-register-indices/prefix-base
export PF_ARM_new_PKG=/data/leleka-e2e/prefill-latency/kernel-iq3s-register-indices/pkg-new PF_ARM_new_TAG=bcbfa2c99422 PF_ARM_new_STATE=/data/leleka-e2e/prefill-latency/kernel-iq3s-register-indices/state-new PF_ARM_new_PREFIX=/data/leleka-e2e/prefill-latency/kernel-iq3s-register-indices/prefix-new
export PF_ARM_OF_B=base PF_ARM_OF_BT=base PF_ARM_OF_K=new
export PF_CELLS=/data/leleka-e2e/quality-245k/runs/memory-256k-codex-session-quota-no-pcie065-vram-floor/reply/fixbug-ledger-r3
export PF_VARIANTS="B.1 K.1 BT.1 K.2 B.2 BT.2 B.3 K.3 BT.3 K.4 B.4 B.5 K.5" PF_MAX=39
export PF_OUT=/data/leleka-e2e/prefill-latency/runs/cpu-expert-kernel-register-indices-vs-base-243k-group-ab-5-pairs
exec bash /data/leleka-e2e/prefill-latency/kernel-iq3s-register-indices/tools/pf_ab_job_q.sh
