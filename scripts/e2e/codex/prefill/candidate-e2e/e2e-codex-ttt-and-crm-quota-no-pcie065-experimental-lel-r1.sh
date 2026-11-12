#!/usr/bin/env bash
# EXPERIMENTAL candidate (not the default): Leleka release package 02c784249a7e with the profile rtx5090-32g + LELEKA_ORIGINAL_SERVE_EXPERT_PER_LAYER=no (global rank fill) + LELEKA_ORIGINAL_SERVE_PCIE_FRAC=0.65, repetition 1, ttt + nestng-crm; queue ONLY after the 256k VRAM/OOM floor of the candidate passed (min free >= 315 MiB, 0 OOM). Saved vanilla cells (VAN, VANL) are symlinked into the run directory and never re-run. Proof of the profile: the "engine environment" line of LEL/stack-r*/up-foreground.txt.
unset CMP_ARM CMP_TASKS CMP_OPTIONAL CMP_REPS CMP_VANILLA_LOSSY CMP_WALL CMP_ROUNDS CMP_RUN CMP_TARBALL CMP_ARM_PROFILE_SET CMP_ARM_PROFILE_OFF
R=/data/leleka-e2e/prefill-latency/runs/e2e-codex-ttt-and-crm-quota-no-pcie065-experimental
mkdir -p $R; for v in VAN VANL; do [ -e $R/$v ] || ln -s /data/leleka-e2e/codex-compare/runs/main/$v $R/$v; done
export CMP_ARM=ours CMP_TASKS="ttt nestng-crm" CMP_REPS="1" CMP_RUN=$R CMP_TARBALL=/data/leleka-e2e/prefill-latency/release-s20/leleka-0.1.0-02c784249a7e-linux-x86_64.tar.xz
export CMP_ARM_PROFILE_SET="LELEKA_ORIGINAL_SERVE_EXPERT_PER_LAYER=no LELEKA_ORIGINAL_SERVE_PCIE_FRAC=0.65"
exec bash /data/leleka-e2e/prefill-latency/tools/cmp_codex_job_profile.sh
