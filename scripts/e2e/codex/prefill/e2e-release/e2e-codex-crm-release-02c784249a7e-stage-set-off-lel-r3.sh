#!/usr/bin/env bash
# BISECT: the five stage-set keys (LOAN_TIERS, DRAFT_CHECK_MERGE, PREFIX_PARK_FAST, DECODE_GRAPH_REUSE, STREAM_MIN) dropped from the profile. Release 02c784249a7e (CMP_OURS_TAG: own package, state and prefix directories; the earlier stage 7 / bisect / candidate runs of 2026-11-12 ran the STALE shared package 17e372944279 and are void), repetition 3. Saved vanilla cells (VAN, VANL) are symlinked and never re-run.
unset CMP_ARM CMP_TASKS CMP_OPTIONAL CMP_REPS CMP_VANILLA_LOSSY CMP_WALL CMP_ROUNDS CMP_RUN CMP_TARBALL CMP_ARM_PROFILE_SET CMP_ARM_PROFILE_OFF CMP_OURS_TAG
R=/data/leleka-e2e/prefill-latency/runs/e2e-codex-crm-release-02c784249a7e-stage-set-off
mkdir -p $R; for v in VAN VANL; do [ -e $R/$v ] || ln -s /data/leleka-e2e/codex-compare/runs/main/$v $R/$v; done
export CMP_ARM=ours CMP_TASKS="nestng-crm" CMP_REPS="3" CMP_RUN=$R CMP_OURS_TAG=02c784249a7e CMP_TARBALL=/data/leleka-e2e/prefill-latency/release-s20/leleka-0.1.0-02c784249a7e-linux-x86_64.tar.xz
export CMP_ARM_PROFILE_OFF="LELEKA_PREFILL_LOAN_TIERS LELEKA_DRAFT_CHECK_MERGE LELEKA_PREFIX_PARK_FAST LELEKA_DECODE_GRAPH_REUSE STRATA_PREFILL_STREAM_MIN"
exec bash /data/leleka-e2e/prefill-latency/tools/cmp_codex_job_profile.sh
