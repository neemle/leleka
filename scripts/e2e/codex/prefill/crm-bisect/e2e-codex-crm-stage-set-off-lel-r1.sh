#!/usr/bin/env bash
# BISECT step 1 of the CRM acceptance regression (default profile 0/3 at 54-55/56 against 56/56 of VAN/VANL): release 02c784249a7e with the five stage-set keys DROPPED from the profile (the state before them: LOAN_TIERS, DRAFT_CHECK_MERGE, PREFIX_PARK_FAST, DECODE_GRAPH_REUSE, STREAM_MIN), repetition 1, nestng-crm only; proof = the "engine environment" line of LEL/stack-r1/up-foreground.txt. Saved vanilla cells (VAN, VANL) symlinked.
unset CMP_ARM CMP_TASKS CMP_OPTIONAL CMP_REPS CMP_VANILLA_LOSSY CMP_WALL CMP_ROUNDS CMP_RUN CMP_TARBALL CMP_ARM_PROFILE_SET CMP_ARM_PROFILE_OFF
R=/data/leleka-e2e/prefill-latency/runs/e2e-codex-crm-stage-set-off
mkdir -p $R; for v in VAN VANL; do [ -e $R/$v ] || ln -s /data/leleka-e2e/codex-compare/runs/main/$v $R/$v; done
export CMP_ARM=ours CMP_TASKS="nestng-crm" CMP_REPS="1" CMP_RUN=$R CMP_TARBALL=/data/leleka-e2e/prefill-latency/release-s20/leleka-0.1.0-02c784249a7e-linux-x86_64.tar.xz
export CMP_ARM_PROFILE_OFF="LELEKA_PREFILL_LOAN_TIERS LELEKA_DRAFT_CHECK_MERGE LELEKA_PREFIX_PARK_FAST LELEKA_DECODE_GRAPH_REUSE STRATA_PREFILL_STREAM_MIN"
exec bash /data/leleka-e2e/prefill-latency/tools/cmp_codex_job_profile.sh
