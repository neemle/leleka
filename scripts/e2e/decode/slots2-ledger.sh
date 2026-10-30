#!/usr/bin/env bash
# claude/slots-footprint2: ONE short ours run with LELEKA_VRAM_LEDGER=1 to read the per-call-site device allocation ledger of the opening stages
# (what the 2094 MiB "prompt executor + MTP drafter" and 944 MiB "MoE arena cache" consist of). Not a measurement of speed. ~5 min.
# HOLDER JOB (rnr5090). Install: cp this file to /data/leleka-e2e/decode/dt/jobs/slots2-ledger.sh; queue stub in ~/work/gpu-runs/holder2/jobs/slots2-ledger.sh
#   (#!/usr/bin/env bash / exec bash /data/leleka-e2e/decode/dt/jobs/slots2-ledger.sh), one line in jobs/PRIORITY.
# BIN=<dt/bin-dir name> (default bin-speedtrain3 = main's engine code for this purpose); extra env of the engine is passed through the variable EXTRA_ENV="A=1 B=2".
set -uo pipefail
D=/data/leleka-e2e/decode/dt
LOCK=/data/leleka-e2e/gpu.lock
BIN=${BIN:-bin-speedtrain3}
TAG=${TAG:-ledger-$BIN}
OUT=/data/leleka-e2e/runs/slots2/$TAG
CORPUS=/data/leleka-e2e/decode/corpus/src/crates
UP=/data/leleka-e2e/decode/assets/expert-profile-upstream.bin
for f in "$UP" "$D/tools/long-session.py" "$D/scripts/e2e/run-e2e.sh" "$D/$BIN/leleka-inference" "$CORPUS/backend-api/src/lib.rs"; do [ -r "$f" ] || { echo "missing $f" >&2; exit 3; }; done
got=0
for _ in $(seq 1 1080); do
  if mkdir "$LOCK" 2>/dev/null; then echo "slots2-ledger $TAG $(date -u +%FT%TZ)" >"$LOCK/owner"; got=1; break; fi
  sleep 5
done
[ $got = 1 ] || { echo "GPU lock held by: $(cat $LOCK/owner 2>/dev/null)"; exit 3; }
if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then echo "GPU busy"; rm -f "$LOCK/owner"; rmdir "$LOCK" 2>/dev/null; exit 3; fi
(
  export E2E_BIN=$D/$BIN E2E_OUT=$OUT
  mkdir -p "$E2E_OUT"
  export LELEKA_BRINGUP_TRACE=1 LELEKA_PREFIX_TRACE=1 LELEKA_VRAM_LEDGER=1
  export LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS=auto E2E_GPU_BUDGET=${GPU_BUDGET:-32819404800}
  export E2E_ENGINE_ARGS="--prefix-cache-mib auto --prefix-cache-tail reply --original-prefill-capacity 8192 --prefix-cache-block 8192 --spec-min-p 0"
  export E2E_SAMPLE_S=10 LELEKA_CHAIN=all LELEKA_ORIGINAL_SERVE_SEED=off LELEKA_ORIGINAL_SERVE_EXPERT_PROFILE=$UP
  unset LELEKA_ORIGINAL_SERVE_SEED_MAX_ROWS LELEKA_SM120_ATTN_DAILY LELEKA_SM120_GU_SWIGLU LELEKA_SM120_SIDE_MIXER LELEKA_SM120_PERF LELEKA_SERVE_DRAFT_AFTER_COMMIT LELEKA_PROMPT_EMBED_ALIAS LELEKA_DENSE_SLAB LELEKA_ORIGINAL_SERVE_DECODE_RESERVE_MIB
  for kv in ${EXTRA_ENV:-}; do export "$kv"; done
  { echo "tag=$TAG bin=$BIN"; date -u +%FT%TZ; sha256sum "$E2E_BIN"/leleka-inference; cat "$E2E_BIN/COMMIT.txt" 2>/dev/null; env | grep -E '^(LELEKA_|STRATA_|E2E_)' | sort; } >"$E2E_OUT/env-arm.txt"
  export E2E_RUN_CMD="python3 -I $D/tools/long-session.py --src $CORPUS --turns 2 --target-tokens 12000 --max-output 40 --min-final-tokens 0"
  bash "$D/scripts/e2e/run-e2e.sh" 2>&1 | grep -a -E "^\{|expert cache|request outcome|ready after|rc=|refus|error|Error|long_session|client exit" | cut -c1-300
)
grep -a -E "^(DBG vram|DBG memory stage|DBG ledger|leleka-serve expert cache)|ledger" "$OUT/inference.log" | cut -c1-400 > "$OUT/ledger.txt"
echo "ledger lines: $(wc -l < "$OUT/ledger.txt") -> $OUT/ledger.txt"
rm -f "$LOCK/owner"; rmdir "$LOCK" 2>/dev/null
