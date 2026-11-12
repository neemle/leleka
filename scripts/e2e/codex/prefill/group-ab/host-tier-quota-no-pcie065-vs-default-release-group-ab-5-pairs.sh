#!/usr/bin/env bash
# GROUP A/B of the EXPERIMENTAL placement candidate (quota=no + PCIe share 0.65) against the shipped default, on the pinned release 02c784249a7e (PROVENANCE git_commit, tarball sha256 254ea79f...).
# Owner 2026-11-12: "measure first" before any decision about the default PCIe share. Engine configured for 262,144 context; the replayed Codex cell is VANL/nestng-crm-r2 (30 requests, same prompts every block).
#   A   = the built-in profile as shipped (per-layer quota yes, PCIe share 0.45)      QN = A + EXPERT_PER_LAYER=no + PCIE_FRAC=0.65 (profile keys, no tracing flag)
#   AT  = A/A twin of A (same environment): the noise floor of the pairs A.k vs AT.k (k = 1..3)
# Arm guard (pf_ab_job_q.sh): the engine-log meta line must show expert_per_layer / pcie_frac of the arm, else the block is marked INVALID.
# Report: ab_report.py RUN_DIR A QN ; ab_report.py RUN_DIR A AT (A/A) ; min free VRAM from mon.csv (memory.free, 1 s samples) per block.
unset PF_VARIANTS PF_CELLS PF_OUT PF_MAX PF_CLIENT PF_TEST_BIN PF_TEST_FILTERS PF_RELEASE_TAG PF_STATE PF_PREFIX
export PF_PKG=/data/leleka-e2e/codex-compare/ours-pkg-02c784249a7e PF_RELEASE_TAG=02c784249a7e
export PF_STATE=/data/leleka-e2e/prefill-latency/state-02c784249a7e PF_PREFIX=/data/leleka-e2e/prefill-latency/prefix-02c784249a7e
export PF_VARIANTS="A.1 QN.1 AT.1 QN.2 A.2 AT.2 A.3 QN.3 AT.3 QN.4 A.4 A.5 QN.5" PF_MAX=30
export PF_OUT=/data/leleka-e2e/prefill-latency/runs/host-tier-quota-no-pcie065-vs-default-release-group-ab-5-pairs
exec bash /data/leleka-e2e/prefill-latency/tools/pf_ab_job_q.sh
