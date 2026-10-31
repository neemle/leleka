#!/usr/bin/env bash
# Holder job (second pilot, after the fixed CODEX_HOME path and date): smoke (smoke-mini once) + determinism pilot2 (fixbug-ledger twice) for the four variants, one stack start per variant.
# The fixbug-ledger cells are matrix cells (repeats 1 and 2 of the study); smoke-mini goes to the set _smoke.
# Install: stub ~/work/gpu-runs/holder2/jobs/cld-pilot2.sh = `exec bash /data/leleka-e2e/codex-lossy-delta/delta/jobs/cld-pilot2.sh`.
set -uo pipefail
B=/data/leleka-e2e/codex-lossy-delta/delta/block.sh
for V in V1 V2 V3 V4; do
  bash "$B" "$V" pilot2 "smoke-mini:1:_smoke fixbug-ledger:1 fixbug-ledger:2"
  echo "=== block $V done rc=$? $(date -u +%FT%TZ)"
  sleep 20
done
