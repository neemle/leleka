#!/usr/bin/env bash
# Architecture debt rework (STRA-338, owner request 2026-11-13: memory port, explicit imports, doc headers): BITWISE identity under teacher forcing of two engine test binaries
# (base = main b5e7c2834 before the work, new = main after it), night5-long-256k, 240 forced tokens a request, top-16 logprob rows + draft trace lines, A/A floor inside each process.
# idP1/idP2 = base/new at the script's pool size (1 CPU worker), idP3/idP4 = base/new with the production pool (15 CPU workers). Same procedure and script as cpu-expert-kernel-register-indices-identity-draftround.
( cd /data/leleka-e2e/prefill-latency/arch-debt-identity && sha256sum --quiet -c MANIFEST.sha256 ) || { echo "arch-debt-identity inputs do not match MANIFEST.sha256" >&2; exit 3; }
export D=/data/leleka-e2e/prefill-latency/arch-debt-identity/dt BASE_BIN=rt-base NEW_BIN=rt-new ID_OUT=/data/leleka-e2e/prefill-latency/runs/arch-debt-rework-identity-draftround MAX_NEW=240 ADAPT=4
export SECOND_ENV="LELEKA_ORIGINAL_SERVE_CPU_WORKERS=15"
unset LELEKA_KAR_SPARSE_EXTENTS_SHA256
if [ -n "${LELEKA_STRA169_KAR_FD:-}" ] && [ -e "/proc/self/fd/$LELEKA_STRA169_KAR_FD" ]; then
  read -r kar_size kar_blocks < <(stat -L -c "%s %b" "/proc/self/fd/$LELEKA_STRA169_KAR_FD")
  if [ $(( kar_blocks * 512 * 2 )) -lt "$kar_size" ]; then export LELEKA_KAR_SPARSE_EXTENTS_SHA256=7568b1211419a7c10a9b39a86230f75b7fa9c02839e36c9b5f2494ec7af72143; fi
fi
exec bash /data/leleka-e2e/prefill-latency/arch-debt-identity/tools/draftround-id-two-binaries.sh
