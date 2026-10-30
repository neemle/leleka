#!/usr/bin/env bash
# One block of the Codex lossy-delta study: start the stack of ONE variant, run a list of cells in it, stop the stack. HOLDER JOB part (ours variants
# need the sealed KAR memfd of the holder; run it from a stub in ~/work/gpu-runs/holder2/jobs/, see delta/jobs/). Test tooling, never in production.
#
#   block.sh VARIANT TAG "task:rep[:set] task:rep ..."
#
#   V1  vanilla Strata 0.2.6, shipped defaults (route tail skip 7 ON by default, STRATA_PREFILL_CPU_SHARE=auto)
#   V2  vanilla Strata 0.2.6, STRATA_ROUTE_TAIL_SKIP=0 STRATA_PREFILL_CPU_SHARE=0   (both lossy defaults off)
#   V3  our port (binaries bin-main), shipped profile shape, LELEKA_ROUTE_TAIL_SKIP=7   (EXPERIMENTAL, output changes)
#   V4  our port (binaries bin-main), shipped profile shape, route tail skip off (default)
#
# Same machine, same 256k context, same model files, same Codex CLI, same logging proxy (temperature 0 injected for all).
# Takes /data/leleka-e2e/gpu.lock for the whole block (the protocol of the other jobs), waits up to 90 minutes for it.
set -uo pipefail
V=${1:?variant V1..V4}; TAG=${2:?tag}; CELLS=${3:?cells}
ROOT=${CLD_ROOT:-/data/leleka-e2e/codex-lossy-delta}
RUNS=${CLD_RUNS:-/data/leleka-e2e/runs/codex-lossy-delta}
DELTA=$ROOT/delta; TASKS=$ROOT/tasks
CODEX=${CLD_CODEX:-/home/para/work/codex-e2e/bin/codex}
LOCK=/data/leleka-e2e/gpu.lock
WALL=${CLD_WALL_LIMIT:-2400}; CAP=${CLD_MAX_ROUNDS:-150}
A=/home/para/work/leleka/models/leleka-gates/assets
STACK=$RUNS/$V/_stack-$TAG
mkdir -p "$STACK"
log() { echo "[block $V $TAG $(date -u +%T)] $*" | tee -a "$STACK/block.sh.log"; }

# ---- guards -----------------------------------------------------------------------------------------------------
[ "$(df --output=avail -B1G /data | tail -1 | tr -d ' ')" -ge 20 ] || { log "refusing: less than 20 GB free on /data"; exit 3; }
python3 -I "$DELTA/taskfile.py" check "$TASKS" >"$STACK/tasks-check.txt" 2>&1 || { log "refusing: task files differ from MANIFEST.sha256"; cat "$STACK/tasks-check.txt"; exit 3; }
[ -x "$CODEX" ] || { log "no codex binary at $CODEX"; exit 3; }
case $V in V1|V2) KIND=vanilla ;; V3|V4) KIND=ours ;; *) log "unknown variant $V"; exit 2 ;; esac

got=0
for _ in $(seq 1 1080); do
  if mkdir "$LOCK" 2>/dev/null; then echo "codex-lossy-delta $V $TAG $(date -u +%FT%TZ)" >"$LOCK/owner"; got=1; break; fi
  sleep 5
done
[ $got = 1 ] || { log "GPU lock held by: $(cat $LOCK/owner 2>/dev/null)"; exit 3; }
MON=; SAMP=
cleanup() {
  [ -n "$MON" ] && kill "$MON" 2>/dev/null
  [ -n "$SAMP" ] && kill "$SAMP" 2>/dev/null
  if grep -q "codex-lossy-delta $V $TAG" "$LOCK/owner" 2>/dev/null; then rm -f "$LOCK/owner"; rmdir "$LOCK" 2>/dev/null; fi
}
trap cleanup EXIT
if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then log "GPU busy, giving up"; exit 3; fi

# ---- monitors (small appends only) -----------------------------------------------------------------------------
( while true; do echo "$(date +%T),$(nvidia-smi --query-gpu=temperature.gpu,utilization.gpu,power.draw,clocks.sm,memory.used --format=csv,noheader)" >>"$STACK/mon.csv"; sleep 10; done ) & MON=$!
( while sleep 10; do echo "$(date +%T) $(grep -E "MemAvailable|Shmem:|Dirty" /proc/meminfo | tr -s ' ' | tr '\n' ' ') $(head -1 /proc/pressure/io) $(head -1 /proc/pressure/memory)"; done >>"$STACK/memsample.txt" 2>/dev/null ) & SAMP=$!

COMMON="--variant $V --tag $TAG --cells \"$CELLS\" --runs-root $RUNS --tasks-root $TASKS --stack-dir $STACK --codex-bin $CODEX --wall-limit $WALL --max-rounds $CAP --active-dir $ROOT/_active"
write_stack_json() {
python3 - "$STACK/stack.json" "$V" "$KIND" <<'PY'
import json, sys, subprocess, os
d = {"variant": sys.argv[2], "kind": sys.argv[3], "host": os.uname().nodename, "kernel": os.uname().release, "env": {}}
for k, v in sorted(os.environ.items()):
    if k.startswith(("STRATA_", "LELEKA_")) and "TOKEN" not in k and "KEY" not in k:
        d["env"][k] = v
d["gpu"] = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,clocks.max.sm", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
d["codex_version"] = subprocess.run([os.environ.get("CLD_CODEX", "/home/para/work/codex-e2e/bin/codex"), "--version"], capture_output=True, text=True).stdout.strip()
json.dump(d, open(sys.argv[1], "w"), indent=1)
PY
}

if [ "$KIND" = ours ]; then
  # ---- our port: the shape of the shipped profile rtx5090-32g.json and of the paired A/B jobs (decode/dt/jobs/speedtrain3-ab.sh), no bring-up tracing
  export E2E_BIN=$ROOT/bin-main E2E_OUT=$STACK
  export LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS=auto E2E_GPU_BUDGET=32819404800
  export E2E_ENGINE_ARGS="--prefix-cache-mib auto --prefix-cache-tail reply --original-prefill-capacity 8192 --prefix-cache-block 8192 --spec-min-p 0"
  export E2E_SAMPLE_S=10 LELEKA_CHAIN=all LELEKA_ORIGINAL_SERVE_SEED=off
  unset LELEKA_ORIGINAL_SERVE_EXPERT_PROFILE LELEKA_ORIGINAL_SERVE_SEED_MAX_ROWS LELEKA_SM120_ATTN_DAILY LELEKA_SM120_GU_SWIGLU LELEKA_SM120_SIDE_MIXER LELEKA_SM120_PERF \
        LELEKA_SERVE_DRAFT_AFTER_COMMIT LELEKA_PROMPT_EMBED_ALIAS LELEKA_VRAM_LEDGER LELEKA_DENSE_SLAB LELEKA_ORIGINAL_SERVE_DECODE_RESERVE_MIB LELEKA_DRAFT_VOCAB \
        LELEKA_BRINGUP_TRACE LELEKA_PREFIX_TRACE LELEKA_ROUTE_TAIL_SKIP LELEKA_ROUTE_TAIL_SKIP_MAX_CACHED
  if [ "$V" = V3 ]; then export LELEKA_ROUTE_TAIL_SKIP=7; EXPECT=on; else EXPECT=off; fi
  write_stack_json
  { echo "variant=$V tag=$TAG"; date -u +%FT%TZ; free -g | sed -n 2p; uptime
    sha256sum "$E2E_BIN"/leleka-inference "$E2E_BIN"/leleka-daemon "$E2E_BIN"/leleka-cli "$E2E_BIN"/strata-next "$A/data/expert-profile.bin"
    cat "$ROOT/bin-main/COMMIT.txt" 2>/dev/null
    env | grep -E '^(LELEKA_|STRATA_|E2E_)' | grep -v -E 'TOKEN|KEY' | sort; } >"$STACK/env-arm.txt"
  export CLD_CODEX=$CODEX
  export E2E_RUN_CMD="python3 -I $DELTA/block.py $COMMON --upstream http://127.0.0.1:8081 --model qwen-iq3 --engine-log $STACK/inference.log --expect-skip $EXPECT"
  bash "$ROOT/run-e2e/run-e2e.sh" 2>&1 | grep -a -v '^$' | cut -c1-300 | tee -a "$STACK/block.sh.log"
  RC=${PIPESTATUS[0]}
  log "run-e2e rc=$RC"
else
  # ---- vanilla Strata 0.2.6 (launcher ~/work/vanilla-strata/control, engine 0.1.50), as in the paired A/B jobs; launcher state redirected into the block directory
  export XDG_CONFIG_HOME=$STACK/xdg-config XDG_STATE_HOME=$STACK/xdg-state
  mkdir -p "$XDG_CONFIG_HOME/strata" "$XDG_STATE_HOME"
  cp ~/.config/strata/settings.json "$XDG_CONFIG_HOME/strata/"
  unset STRATA_ROUTE_TAIL_SKIP STRATA_PREFILL_CPU_SHARE STRATA_DECODE_TIMING STRATA_VERIFY_PROFILE
  if [ "$V" = V2 ]; then export STRATA_ROUTE_TAIL_SKIP=0 STRATA_PREFILL_CPU_SHARE=0; EXPECT=off; else EXPECT=on; fi
  write_stack_json
  S=$HOME/work/vanilla-strata/control/bin/strata
  { echo "variant=$V tag=$TAG"; date -u +%FT%TZ; free -g | sed -n 2p; uptime
    sha256sum "$HOME/.local/share/strata/components/engine/0.1.50-linux-x86_64-cuda-cuda13/strata"; cat "$HOME/work/vanilla-strata/control/VERSION" "$HOME/work/vanilla-strata/control/COMMIT" 2>/dev/null
    env | grep -E '^(STRATA_|LELEKA_)' | sort; } >"$STACK/env-arm.txt"
  cd "$HOME/work/vanilla-strata/control"
  T0=$(date +%s)
  timeout 2400 "$S" launch --model iq3_s --family qwen --model-path "$A/model" --context 256k --kv int8 --vision off --parallel 1 --tune skip --access local --port 8090 --no-api-key --no-tui --yes >"$STACK/launch.out" 2>&1
  echo "launch_rc=$? ready_wall_s=$(( $(date +%s) - T0 ))" >>"$STACK/env-arm.txt"
  ENGLOG=$XDG_STATE_HOME/strata/launch/iq3_s-256k.engine.log
  if curl -fs http://127.0.0.1:8090/v1/models >"$STACK/models.json"; then
    export CLD_CODEX=$CODEX E2E_API_KEY=none
    python3 -I "$DELTA/block.py" --variant "$V" --tag "$TAG" --cells "$CELLS" --runs-root "$RUNS" --tasks-root "$TASKS" --stack-dir "$STACK" --codex-bin "$CODEX" \
      --wall-limit "$WALL" --max-rounds "$CAP" --active-dir "$ROOT/_active" --upstream http://127.0.0.1:8090 --model auto --engine-log "$ENGLOG" --expect-skip "$EXPECT" 2>&1 | tee -a "$STACK/block.sh.log"
    RC=${PIPESTATUS[0]}
    cp "$ENGLOG" "$STACK/engine.log"
  else
    log "vanilla did not become ready"; RC=6
  fi
  "$S" launch --stop >>"$STACK/launch.out" 2>&1
  sleep 8
  log "vanilla block rc=$RC"
fi
date -u +%FT%TZ >"$STACK/block.end"
exit "${RC:-0}"
