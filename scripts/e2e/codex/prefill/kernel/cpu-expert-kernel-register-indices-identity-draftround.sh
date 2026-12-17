#!/usr/bin/env bash
# Stage 6b step 3 (CPU expert kernels IQ3_S register grid indices + IQ4_NL even/odd accumulators, commit 0c48c823e): BITWISE identity under teacher forcing, two engine test binaries
# (base = main with the kernel commit reverted, new = main), night5-long-256k, 240 forced tokens a request, top-16 logprob rows + draft trace lines, A/A floor inside each process.
# idP1/idP2 = base/new at the script's pool size (1 CPU worker), idP3/idP4 = base/new with the production pool (15 CPU workers).
( cd /data/leleka-e2e/prefill-latency/kernel-iq3s-register-indices && sha256sum --quiet -c MANIFEST.sha256 ) || { echo "kernel-iq3s inputs do not match MANIFEST.sha256" >&2; exit 3; }
export D=/data/leleka-e2e/prefill-latency/kernel-iq3s-register-indices/dt BASE_BIN=rt-base NEW_BIN=rt-new ID_OUT=/data/leleka-e2e/prefill-latency/runs/cpu-expert-kernel-register-indices-identity-draftround MAX_NEW=240 ADAPT=4
export SECOND_ENV="LELEKA_ORIGINAL_SERVE_CPU_WORKERS=15"
unset LELEKA_KAR_SPARSE_EXTENTS_SHA256
if [ -n "${LELEKA_STRA169_KAR_FD:-}" ] && [ -e "/proc/self/fd/$LELEKA_STRA169_KAR_FD" ]; then
  read -r kar_size kar_blocks < <(stat -L -c "%s %b" "/proc/self/fd/$LELEKA_STRA169_KAR_FD")
  if [ $(( kar_blocks * 512 * 2 )) -lt "$kar_size" ]; then export LELEKA_KAR_SPARSE_EXTENTS_SHA256=ba8cdbeee42d9249352f6264291ecb7e4fb12722e71b87c81d8680e05dd2089b; fi
fi
exec bash /data/leleka-e2e/prefill-latency/kernel-iq3s-register-indices/tools/draftround-id-two-binaries.sh
