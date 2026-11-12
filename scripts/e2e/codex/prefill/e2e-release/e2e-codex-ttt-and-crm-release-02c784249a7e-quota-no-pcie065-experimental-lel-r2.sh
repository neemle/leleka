#!/usr/bin/env bash
# EXPERIMENTAL candidate (quota=no, PCIe share 0.65); not the default. Release 02c784249a7e (CMP_OURS_TAG: own package, state and prefix directories; the earlier stage 7 / bisect / candidate runs of 2026-11-12 ran the STALE shared package 17e372944279 and are void), repetition 2. Saved vanilla cells (VAN, VANL) are symlinked and never re-run.
unset CMP_ARM CMP_TASKS CMP_OPTIONAL CMP_REPS CMP_VANILLA_LOSSY CMP_WALL CMP_ROUNDS CMP_RUN CMP_TARBALL CMP_ARM_PROFILE_SET CMP_ARM_PROFILE_OFF CMP_OURS_TAG
R=/data/leleka-e2e/prefill-latency/runs/e2e-codex-ttt-and-crm-release-02c784249a7e-quota-no-pcie065-experimental
mkdir -p $R; for v in VAN VANL; do [ -e $R/$v ] || ln -s /data/leleka-e2e/codex-compare/runs/main/$v $R/$v; done
export CMP_ARM=ours CMP_TASKS="ttt nestng-crm" CMP_REPS="2" CMP_RUN=$R CMP_OURS_TAG=02c784249a7e CMP_TARBALL=/data/leleka-e2e/prefill-latency/release-s20/leleka-0.1.0-02c784249a7e-linux-x86_64.tar.xz
export CMP_ARM_PROFILE_SET="LELEKA_ORIGINAL_SERVE_EXPERT_PER_LAYER=no LELEKA_ORIGINAL_SERVE_PCIE_FRAC=0.65"
exec bash /data/leleka-e2e/prefill-latency/tools/cmp_codex_job_profile.sh
