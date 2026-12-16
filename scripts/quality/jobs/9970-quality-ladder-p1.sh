set -uo pipefail
# Quality gate: where does the one outlier row (prompt 1, generated token 2, input token <think> 248068, position 66) leave the Original?
# Both engines dump the residual after every layer half ("ladder": 96 frames x rows x 4*2560 f32) for the same path B1 (prompt 1 + its first 22 Original tokens):
# the port teacher-forced (static tier, seed off, LELEKA_TRACE_RESIDUAL/LADDER), the numerics-orig build of the Original through the verify windows
# (LELEKA_NUM_RESID_DIR / LELEKA_NUM_LADDER, same configuration as R1). Compared offline by q_ladder.py.
source ~/work/gpu-runs/quality/q-common.sh
mem_ok 60 || { echo "abort: MemAvailable < 60 GiB"; exit 3; }
header; sha256sum $BIN
D=$Q/ladder; rm -rf $D; mkdir -p $D/port $D/orig $D/force
sed -n '2p' $G/prompts.txt > $D/prompts.txt
cp $Q/cases/B1.ids $D/force/c0.truth
port_env
echo "=== port ladder"; date -u +%FT%TZ
env LELEKA_ORIGINAL_SERVE_SMOKE=yes LELEKA_SMOKE_PROMPTS=$D/prompts.txt LELEKA_SMOKE_MAX_NEW=128 LELEKA_SMOKE_MIN_P=0.5 LELEKA_SMOKE_REPEAT=1 \
  LELEKA_SMOKE_FORCE_DIR=$D/force LELEKA_SMOKE_FORCE_PASSES=1 $PORT_TIER LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=0 LELEKA_ORIGINAL_SERVE_SEED=off \
  LELEKA_TRACE_RESIDUAL=$D/port LELEKA_TRACE_LADDER=1 LELEKA_TRACE_PLE=1 \
  $BIN --ignored --test-threads=1 --nocapture original_serve_smoke_prompt_decode 2>&1 \
  | grep -a -E '^[0-9]+	|^DBG (corpus|logprobs|residual|forced)|test result|panicked|FAILED' > $D/port.log
echo "rc=${PIPESTATUS[0]}"; date -u +%FT%TZ
grep -a -c "DBG residual window" $D/port.log; ls $D/port | wc -l
export ORIG_BIN=$HOME/work/numerics-orig/build/strata LELEKA_NUM_RESID_DIR=$D/orig LELEKA_NUM_LADDER=1
orig_run ladder-orig B1 0 "" --prefill 2048 --max-context 4096 --short-read 4096 --prompt-cache 0 $(kar_args) --expert-cache 2048 --expert-cache-per-layer --adapt-every 0
ls $D/orig | wc -l; du -sh $D
date -u +%FT%TZ
