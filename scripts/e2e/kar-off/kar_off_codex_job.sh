#!/usr/bin/env bash
# KAR on / off at agent level (docs/experiments/kar-off-ab-5090.md): real Codex CLI sessions on the two frozen tasks of the codex-compare study, same cell runner (cell.py, logging proxy,
# temperature 0 injected, acceptance), arm by arm. Payload of a holder-free window (kar_off_window.sh). Variants: LELK = KAR (shipped rtx5090-32g, own sparse memfd), LELG = GGUF PLE
# (rtx5090-32g-gguf-ple); both are STANDALONE stacks of the same package, so they differ only in the PLE source.
#   KO_SEQ    space separated "arm:rep" blocks, default "kar:1 gguf:1 gguf:2 kar:2 kar:3 gguf:3" (balanced)   KO_TASKS (default "ttt nestng-crm")   KO_WALL (3000)  KO_ROUNDS (150)
#   KO_OUT    result dir (default $K/runs/codex)
# One block = one stack start, the warm-up cell smoke-mini and the cells of ONE repetition (task order alternates with the repetition, as in cmp_codex_job.sh).
set -uo pipefail
. /data/leleka-e2e/kar-off-ab/tools/kar_off_common.sh
OUT=${KO_OUT:-$K/runs/codex}
SEQ=${KO_SEQ:-"kar:1 gguf:1 gguf:2 kar:2 kar:3 gguf:3"}
TASKS=${KO_TASKS:-"ttt nestng-crm"}
WALL=${KO_WALL:-3000}; ROUNDS=${KO_ROUNDS:-150}
TASKS_ROOT=$CMP/tasks; CELLPY=$CMP/delta/cell.py; CODEX=/home/para/work/codex-e2e/bin/codex
NODE_BIN=$(ls -d "$CMP"/toolchain/node-v*-linux-x64/bin 2>/dev/null | tail -1); NM=$CMP/nm
mkdir -p "$OUT"
exec > >(tee -a "$OUT/job-$(date -u +%H%M%S).log") 2>&1
KO_SUP_PID=; KO_SAMPLER_PID=
cleanup() { ko_sampler_stop; ko_stop; ko_release; ko_note "codex job ended: $OUT"; }
trap cleanup EXIT
( cd "$CMP" && sha256sum --quiet -c INSTALL.sha256 ) || { echo "codex-compare tools differ from INSTALL.sha256"; exit 3; }
python3 -I "$CMP/delta/taskfile.py" check "$TASKS_ROOT" >"$OUT/tasks-check.txt" 2>&1 || { echo "task files differ from their manifest"; cat "$OUT/tasks-check.txt"; exit 3; }
for t in smoke-mini $TASKS; do [ -f "$TASKS_ROOT/$t/task.md" ] || { echo "task $t is not installed"; exit 3; }; done
[ -x "$CODEX" ] && [ -n "$NODE_BIN" ] && [ -x "$NODE_BIN/node" ] && [ -f "$CMP/toolchain/NESTNG_OK" ] || { echo "no codex / node toolchain"; exit 3; }
ko_guard "$OUT" || exit $?
ko_note "codex job started: seq [$SEQ] tasks [$TASKS] out $OUT"
export PATH=$NODE_BIN:$PATH NG_CLI_ANALYTICS=false npm_config_cache=/tmp/kar-off-npm-cache npm_config_update_notifier=false npm_config_fund=false npm_config_audit=false CI=1
for arm in kar gguf; do ko_prepare "$arm" || { echo "cannot prepare arm $arm"; exit 6; }; done
for blk in $SEQ; do
  arm=${blk%%:*}; rep=${blk##*:}
  case $arm in kar) VAR=LELK;; gguf) VAR=LELG;; *) echo "bad block $blk"; continue;; esac
  STK=$OUT/$VAR/stack-r$rep; mkdir -p "$STK"
  # skip a block whose cells all exist
  todo=0; for t in $TASKS; do [ -f "$OUT/$VAR/$t-r$rep/cell.json" ] || todo=1; done
  [ $todo = 0 ] && { ko_log "block $blk already done: skipped"; continue; }
  { date -u +%FT%TZ; uname -r; free -g | sed -n 2p; uptime; "$CODEX" --version; node --version; } >"$STK/host.txt"
  ko_sampler "$STK/host.tsv"
  if ! ko_start "$arm" "$STK"; then ko_sampler_stop; ko_stop; continue; fi
  if [ "$arm" = gguf ]; then fincore -b -o RES,SIZE "$SHARD1" >"$STK/fincore-before.txt" 2>&1; cat "$SHARD1" >/dev/null; fincore -b -o RES,SIZE "$SHARD1" >"$STK/fincore-after.txt" 2>&1; fi
  ST=$(ko_state "$arm"); KEY=$(cat "$ST/api-key")
  list="smoke-mini $TASKS"
  [ $((rep % 2)) = 0 ] && list="smoke-mini $(echo $TASKS | tr ' ' '\n' | tac | tr '\n' ' ')"
  for task in $list; do
    CELL=$OUT/$VAR/$task-r$rep; r=$rep
    [ "$task" = smoke-mini ] && { CELL=$OUT/$VAR/smoke-mini-r$((100 + rep)); r=$((100 + rep)); }
    [ -f "$CELL/cell.json" ] && { ko_log "cell $CELL already done: skipped"; continue; }
    link=""; [ "$task" = nestng-crm ] && link="--link-tree backend/node_modules=$NM/backend/node_modules --link-tree frontend/node_modules=$NM/frontend/node_modules"
    t1=$(date +%s)
    E2E_API_KEY=$KEY CLD_CODEX=$CODEX timeout $((WALL + 900)) python3 -I "$CELLPY" --cell-dir "$CELL" --variant "$VAR" --task "$task" --rep "$r" \
      --tasks-root "$TASKS_ROOT" --upstream http://127.0.0.1:8081 --upstream-model qwen-iq3 --codex-bin "$CODEX" --wall-limit "$WALL" --max-rounds "$ROUNDS" \
      --engine-log "$ST/logs/engine.log" --active-dir "$OUT/active-$VAR" --config-extra 'model_auto_compact_token_limit = 100000000' $link >"$CELL.out" 2>&1
    ko_log "cell $VAR $task r$rep rc=$? $(( $(date +%s) - t1 )) s: $(tail -1 "$CELL.out" | cut -c1-200)"
  done
  cp "$ST/logs/engine.log" "$STK/engine.log" 2>/dev/null; cp "$ST/logs/requests.log" "$STK/requests.log" 2>/dev/null
  ko_sampler_stop; ko_stop
done
ko_log "done"
