#!/usr/bin/env bash
# Bitwise probes of the three new verify-graph switches, kernel level, before the teacher-forced identity job (ledger rows S11, S9, U5a):
#   combine_head_probe  : LELEKA_SM120_COMBINE_VEC4 (sm120_combine_vec4) and LELEKA_SM120_HEAD_MIX_MULTI against the sealed chain, T = 1..8, three seeds
#   gr_down_fused_probe : LELEKA_SM120_GR_DOWN_FUSED (leleka_gr_down_fused_t2w8) against chain_gr_split + chain_gr_down_t2w8_nb4, T = 1..8, apply 0/1, three scales
# Run 2: the frozen directory lost the executable bit in the tarball (first run: "Permission denied", exit 126), so the job copies it to a writable run directory
# after the manifest check and runs the copies. Small GPU job (a few minutes, no model): takes /data/leleka-e2e/gpu.lock like the other short stubs. Inputs are frozen in the directory below
# (MANIFEST.sha256, built in WSL from the speed-vs-strata branch merge of s11-s9-combine-headmix and u5a-gr-down-fused); the job refuses to run on a mismatch.
set -uo pipefail
D=/data/leleka-e2e/spd-gap/probes/verify-s11-s9-u5a-bitwise-probes
LOCK=/data/leleka-e2e/gpu.lock
NAME=verify-s11-s9-u5a-bitwise-probes-run2
OUT=$D/../$NAME.result.txt
export LD_LIBRARY_PATH=$HOME/cuda-toolkits/13.2.2/lib64:${LD_LIBRARY_PATH:-}
cd "$D" || { echo "no $D"; exit 2; }
sha256sum --quiet -c MANIFEST.sha256 || { echo "MANIFEST.sha256 does not match the files in $D"; exit 5; }
RUN=$D/../$NAME.exec
rm -rf "$RUN"; mkdir -p "$RUN" && cp -r combine grdown "$RUN"/ && chmod -R u+rwx "$RUN" || { echo "cannot stage $RUN"; exit 6; }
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
  echo "== combine_head_probe"; timeout 900 "$RUN"/combine/combine_head_probe "$RUN"/combine/ptx; echo "exit $?"
  echo "== gr_down_fused_probe"; timeout 900 "$RUN"/grdown/gr_down_fused_probe "$RUN"/grdown/ptx; echo "exit $?"
} 2>&1 | tee "$OUT"
