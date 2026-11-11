#!/usr/bin/env bash
# Bitwise probe of LELEKA_SM120_HEAD_CHAIN_BATCH (ledger R8) at kernel level: sm120_head_chain.ptx entries against the sealed per-row chain, T 1..8, 3 seeds incl. special values, group offsets; every byte of R, xn, lo, gated, mixed. Expected: SUMMARY failures=0.
# Small GPU job (minutes, no model), takes /data/leleka-e2e/gpu.lock; inputs frozen (MANIFEST.sha256), the job runs copies with the executable bit.
set -uo pipefail
D=/data/leleka-e2e/spd-gap/probes/verify-tail-head-chain-bitwise-probe
LOCK=/data/leleka-e2e/gpu.lock
NAME=verify-tail-head-chain-bitwise-probe
OUT=$D/../$NAME.result.txt
export LD_LIBRARY_PATH=$HOME/cuda-toolkits/13.2.2/lib64:${LD_LIBRARY_PATH:-}
cd "$D" || { echo "no $D"; exit 2; }
sha256sum --quiet -c MANIFEST.sha256 || { echo "MANIFEST.sha256 does not match the files in $D"; exit 5; }
RUN=$D/../$NAME.exec
rm -rf "$RUN"; mkdir -p "$RUN" && cp -r headchain "$RUN"/ && chmod -R u+rwx "$RUN" || { echo "cannot stage $RUN"; exit 6; }
got=0
for _ in $(seq 1 360); do
  if mkdir "$LOCK" 2>/dev/null; then echo "$NAME $(date -u +%FT%TZ)" >"$LOCK/owner"; got=1; break; fi
  sleep 5
done
[ $got = 1 ] || { echo "GPU lock held by: $(cat "$LOCK/owner" 2>/dev/null)"; exit 3; }
release() { if grep -q "$NAME" "$LOCK/owner" 2>/dev/null; then rm -f "$LOCK/owner"; rmdir "$LOCK"; fi; }
trap release EXIT
{
  date -u +%FT%TZ; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
  echo "== sm120_probe_head_chain (R8)"; timeout 900 "$RUN"/headchain/sm120_probe_head_chain "$RUN"/headchain/ptx; echo "exit $?"
} 2>&1 | tee "$OUT"
