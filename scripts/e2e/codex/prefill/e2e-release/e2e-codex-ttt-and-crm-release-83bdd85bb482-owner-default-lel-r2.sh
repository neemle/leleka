#!/usr/bin/env bash
# CONFIRMATION of the owner default of 2026-11-12 (quota=no + PCIe 0.65 are profile keys now, NO profile patch). Release 83bdd85bb482 (commit 83bdd85bb48226a41bcec6034d87e1ea6528b570, CMP_OURS_TAG: own package, state and prefix directories); compare with the candidate (CRM 179.4 tok/s, ttt about 180) and the old default (CRM 169.4, ttt about 172), repetition 2. Saved vanilla cells (VAN, VANL) are symlinked and never re-run.
unset CMP_ARM CMP_TASKS CMP_OPTIONAL CMP_REPS CMP_VANILLA_LOSSY CMP_WALL CMP_ROUNDS CMP_RUN CMP_TARBALL CMP_ARM_PROFILE_SET CMP_ARM_PROFILE_OFF CMP_OURS_TAG
R=/data/leleka-e2e/prefill-latency/runs/e2e-codex-ttt-and-crm-release-83bdd85bb482-owner-default
mkdir -p $R; for v in VAN VANL; do [ -e $R/$v ] || ln -s /data/leleka-e2e/codex-compare/runs/main/$v $R/$v; done
export CMP_ARM=ours CMP_TASKS="ttt nestng-crm" CMP_REPS="2" CMP_RUN=$R CMP_OURS_TAG=83bdd85bb482 CMP_TARBALL=/data/leleka-e2e/prefill-latency/release-s22/leleka-0.1.0-83bdd85bb482-linux-x86_64.tar.xz

exec bash /data/leleka-e2e/prefill-latency/tools/cmp_codex_job_profile.sh
