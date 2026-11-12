#!/usr/bin/env bash
# HOLDER JOB. Plan 6c identity gate of LELEKA_PLE_ON_CHAIN (bitwise): draftround-id.sh, teacher-forced night5-long-256k (5 requests, 240 forced tokens each), top-16 logprob rows
# and the draft trace of every window, two arms per process (the A/A floor), ONE test binary for all three processes:
#   idP1 reference (switch unset)   idP2 LELEKA_PLE_ON_CHAIN=on   idP3 LELEKA_PLE_ON_CHAIN=verify (every row taken from the cache is also gathered directly and compared bit for bit)
# Test binary: release lib tests of leleka-engine-qwen35-cuda built from the branch commit (sha256 recorded by the gate in $ID_OUT/rt.sha256).
# Proof that the path ran: the `DBG profile` lines of the processes carry `ple.ahead` and `ple.ahead_hit` (the gate exports LELEKA_SERVE_PROFILE=1); the verify process prints
# `leleka-ple-on-chain: verified N window rows equal to a direct gather` and never `MISMATCH`.
unset ID_BIN P1_ENV P2_ENV P3_ENV P4_ENV ID_OUT MAX_NEW ADAPT SKIP_P1 D DR
export D=/data/leleka-e2e/prefill-latency/host-round/dt DR=/data/leleka-e2e/draft-round
export ID_BIN=rt-host-round-ple-on-chain
export P2_ENV="LELEKA_PLE_ON_CHAIN=on" P3_ENV="LELEKA_PLE_ON_CHAIN=verify"
export ID_OUT=/data/leleka-e2e/prefill-latency/runs/decode-ple-rows-on-chain-identity-teacher-forced-draftround-reference-vs-on-vs-verify
exec bash /data/leleka-e2e/spd-gap/tools/draftround-id.sh
