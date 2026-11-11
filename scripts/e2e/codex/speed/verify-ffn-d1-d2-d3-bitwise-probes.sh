#!/usr/bin/env bash
# Bitwise probes of the three FFN-phase switches of the verify graph, kernel level, before the teacher-forced identity job (ledger rows S7/D1, D2, D3):
#   sm120_probe down        : LELEKA_SM120_DOWN_SUB16 (sm120_moe_down_20/_42) against window_moe_down_<T>, T 1-8, 0-16 groups, grid.y cap and 4
#   sm120_probe_hits        : LELEKA_SM120_HITS_IN_COMBINE (leleka_verify_combine_k10_vec4_hits) against add_hits + combine (scalar and vec4), signed zeros
#   sm120_probe_waitrows    : LELEKA_SM120_WAIT_M_ROWS (leleka_verify_wait_copy_rows) against wait M + copy rows, late flag, T 1-8
# Small GPU job (minutes, no model): takes /data/leleka-e2e/gpu.lock like the other short stubs. Inputs are frozen in the directory below (MANIFEST.sha256, built in WSL from
# the speed-vs-strata branch merge of ffn-down-sub16, ffn-hits-combine, ffn-wait-m-rows); the job refuses to run on a mismatch and runs copies with the executable bit.
set -uo pipefail
D=/data/leleka-e2e/spd-gap/probes/verify-ffn-d1-d2-d3-bitwise-probes
LOCK=/data/leleka-e2e/gpu.lock
NAME=verify-ffn-d1-d2-d3-bitwise-probes
OUT=$D/../$NAME.result.txt
export LD_LIBRARY_PATH=$HOME/cuda-toolkits/13.2.2/lib64:${LD_LIBRARY_PATH:-}
cd "$D" || { echo "no $D"; exit 2; }
sha256sum --quiet -c MANIFEST.sha256 || { echo "MANIFEST.sha256 does not match the files in $D"; exit 5; }
RUN=$D/../$NAME.exec
rm -rf "$RUN"; mkdir -p "$RUN" && cp -r down hits waitrows "$RUN"/ && chmod -R u+rwx "$RUN" || { echo "cannot stage $RUN"; exit 6; }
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
  echo "== sm120_probe down (D1)"; timeout 900 "$RUN"/down/sm120_probe "$RUN"/down/ptx down; echo "exit $?"
  echo "== sm120_probe_hits (D2)"; timeout 900 "$RUN"/hits/sm120_probe_hits "$RUN"/hits/ptx; echo "exit $?"
  echo "== sm120_probe_waitrows (D3)"; timeout 900 "$RUN"/waitrows/sm120_probe_waitrows "$RUN"/waitrows/ptx; echo "exit $?"
} 2>&1 | tee "$OUT"
