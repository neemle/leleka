#!/usr/bin/env bash
# HOLDER JOB (rerun: the first run stopped at once, its tools symlink pointed at a directory without q_pair.py; the job now makes the link itself). Plan 6c identity gate of LELEKA_PLE_ON_CHAIN (bitwise): draftround-id.sh, teacher-forced night5-long-256k (5 requests, 240 forced tokens each), top-16 logprob rows
# and the draft trace of every window, two arms per process (the A/A floor), ONE test binary for all three processes:
#   idP1 reference (switch unset)   idP2 LELEKA_PLE_ON_CHAIN=on   idP3 LELEKA_PLE_ON_CHAIN=verify (every row taken from the cache is also gathered directly and compared bit for bit)
# Test binary: release lib tests of leleka-engine-qwen35-cuda built from the branch commit (host-round/MANIFEST.sha256 holds its digest; the gate also records it in $ID_OUT/rt.sha256).
# Proof that the path ran: the `DBG profile` lines of the processes carry `ple.ahead` and `ple.ahead_hit` (the gate exports LELEKA_SERVE_PROFILE=1); the verify process prints
# `leleka-ple-on-chain: verified N window rows equal to a direct gather` and never `MISMATCH`.
( cd /data/leleka-e2e/prefill-latency/host-round && sha256sum --quiet -c MANIFEST.sha256 ) || { echo "host-round inputs do not match MANIFEST.sha256" >&2; exit 3; }
unset ID_BIN P1_ENV P2_ENV P3_ENV P4_ENV ID_OUT MAX_NEW ADAPT SKIP_P1 D DR
export D=/data/leleka-e2e/prefill-latency/host-round/dt DR=/data/leleka-e2e/draft-round
export ID_BIN=rt-host-round-ple-on-chain-22d9689e73cd MAX_NEW=240 ADAPT=4
export P2_ENV="LELEKA_PLE_ON_CHAIN=on" P3_ENV="LELEKA_PLE_ON_CHAIN=verify"
export ID_OUT=/data/leleka-e2e/prefill-latency/runs/decode-ple-rows-on-chain-identity-teacher-forced-draftround-reference-vs-on-vs-verify-rerun
ln -sfn /data/leleka-e2e/decode/dt/tools "$D/tools"   # q_pair.py, q_tail_gate.py (the gate reads $D/tools)
unset LELEKA_KAR_SPARSE_EXTENTS_SHA256
if [ -n "${LELEKA_STRA169_KAR_FD:-}" ] && [ -e "/proc/self/fd/$LELEKA_STRA169_KAR_FD" ]; then
  read -r kar_size kar_blocks < <(stat -L -c "%s %b" "/proc/self/fd/$LELEKA_STRA169_KAR_FD")
  if [ $(( kar_blocks * 512 * 2 )) -lt "$kar_size" ]; then export LELEKA_KAR_SPARSE_EXTENTS_SHA256=7568b1211419a7c10a9b39a86230f75b7fa9c02839e36c9b5f2494ec7af72143; fi
fi
exec bash /data/leleka-e2e/spd-gap/tools/draftround-id.sh
