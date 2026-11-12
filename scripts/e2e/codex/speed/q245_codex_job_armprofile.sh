#!/usr/bin/env bash
# 245k study, tool-call integrity (STRA-328): the real Codex CLI at long context (a ~160k-token AGENTS.md pad in CODEX_HOME + the frozen task set),
# against the port with prefix_cache_tail=reply (shipped), the port with the tail off, and the Original (vanilla Strata 0.2.6). Test tooling, never in serving.
#
#   QC_MODE=ours     HOLDER JOB (inherits the sealed KAR memfd): unpacks the release package, `leleka up --foreground --kar-fd` once per arm in QC_ARMS
#                    ("reply off"; reply = the profile's shipped tail, off = `--prefix-cache-tail off`), cells in each, SIGTERM.
#   QC_MODE=vanilla  holder-free window payload (started by q245_window.sh with Q_PAYLOAD=q245_codex_job.sh): vanilla launcher, both lossy defaults off
#                    (STRATA_ROUTE_TAIL_SKIP=0, STRATA_PREFILL_CPU_SHARE=0), cells, `launch --stop`.
#   QC_TASKS ("fixbug-ledger debuglog-sched")  QC_REPS ("1 2 3")  QC_PAD (default $Q/inputs/codex/pad.md)  QC_RUN (output dir)  QC_TAG (cell label suffix)
#   QC_CAPTURE=1 (ours): LELEKA_CAPTURE_DIR=$RUN/capture-<arm> (prompt and generated token ids of every request, for the teacher-forced scoring)
#   QC_TARBALL (ours, default the final release package)   QC_WALL (cell wall limit s, default 1800)   QC_ROUNDS (round cap, default 150)
# One cell = cell.py of the codex-lossy-delta study (logging proxy, temperature 0 injected for every variant, task acceptance) + the pad. Cell order alternates
# the tasks inside each repetition. Output: $RUN/<arm>/<task>-r<rep>/ (cell.json, proxy/, acceptance.log, codex-events.jsonl ...), $RUN/<arm>/stack/.
set -uo pipefail
MODE=${QC_MODE:?QC_MODE ours|vanilla}
Q=/data/leleka-e2e/quality-245k
CLD=/data/leleka-e2e/codex-lossy-delta
TASKS_ROOT=$CLD/tasks
CODEX=/home/para/work/codex-e2e/bin/codex
LOCK=/data/leleka-e2e/gpu.lock
G=$HOME/work/gpu-runs
A=/home/para/work/leleka/models/leleka-gates/assets
CUBLAS=$HOME/cuda-toolkits/cublas-12.9.1.4/lib
PAD=${QC_PAD:-$Q/inputs/codex/pad.md}
TASKS=${QC_TASKS:-"fixbug-ledger debuglog-sched"}
REPS=${QC_REPS:-"1 2 3"}
RUN=${QC_RUN:-$Q/runs/codex-$MODE-$(date -u +%Y%m%dT%H%M%SZ)}
WALL=${QC_WALL:-1800}; ROUNDS=${QC_ROUNDS:-150}
CONFIG_EXTRA='model_auto_compact_token_limit = 100000000'
mkdir -p "$RUN"
exec > >(tee -a "$RUN/job.log") 2>&1
log() { echo "[q245-codex $MODE $(date -u +%T)] $*"; }
note() { echo "[$(date -u +%FT%TZ)] [DEV quality-245k] $*" >>/data/leleka-e2e/decode/notes.md; }

# ---- guards ---------------------------------------------------------------------------------------------------------------------------------
( cd / && sha256sum --quiet -c "$Q/inputs/codex/MANIFEST.sha256" ) || { echo "codex inputs differ from MANIFEST.sha256"; exit 3; }
python3 -I "$Q/codex/delta/taskfile.py" check "$TASKS_ROOT" >"$RUN/tasks-check.txt" 2>&1 || { echo "task files differ from their manifest"; cat "$RUN/tasks-check.txt"; exit 3; }
[ -x "$CODEX" ] || { echo "no codex binary"; exit 3; }
[ -f "$PAD" ] || { echo "no pad $PAD"; exit 3; }
STANDALONE=0; FD=${LELEKA_STRA169_KAR_FD:-}
if [ "$MODE" = ours ]; then
  readlink "/proc/self/fd/$FD" 2>/dev/null | grep -q '^/memfd:' || { echo "ours mode needs the holder's sealed memfd"; exit 3; }
  [ -d "$G/MODEL.lock" ] || { echo "MODEL.lock is not held"; exit 3; }
else
  mkdir "$G/MODEL.lock" 2>/dev/null || { echo "MODEL.lock is held (holder still up?)"; exit 3; }; STANDALONE=1
fi
got=0
for _ in $(seq 1 4320); do
  if mkdir "$LOCK" 2>/dev/null; then echo "quality-245k codex $MODE $(date -u +%FT%TZ) $RUN" >"$LOCK/owner"; got=1; break; fi
  sleep 5
done
[ $got = 1 ] || { echo "GPU lock held by: $(cat $LOCK/owner 2>/dev/null)"; [ $STANDALONE = 1 ] && rmdir "$G/MODEL.lock"; exit 3; }
SUP_PID=
stop_stack() {
  if [ -n "$SUP_PID" ] && kill -0 "$SUP_PID" 2>/dev/null; then kill -TERM "$SUP_PID" 2>/dev/null; for _ in $(seq 1 120); do kill -0 "$SUP_PID" 2>/dev/null || break; sleep 2; done; fi
  SUP_PID=
}
cleanup() {
  stop_stack
  pkill -KILL -f "$RUN/prefix/bin/" 2>/dev/null
  if [ "$MODE" = vanilla ]; then ( cd "$HOME/work/vanilla-strata/control" && ./bin/strata launch --stop >/dev/null 2>&1 ); fi
  sleep 3
  rm -f "$LOCK/owner"; rmdir "$LOCK" 2>/dev/null
  [ $STANDALONE = 1 ] && rmdir "$G/MODEL.lock" 2>/dev/null
  note "codex job $MODE ended: $RUN"
}
trap cleanup EXIT
note "codex job $MODE started: $RUN tasks=[$TASKS] reps=[$REPS] pad=$(wc -c <"$PAD") bytes; holds gpu.lock"
if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ]; then echo "something uses the GPU"; exit 3; fi
if pgrep -u "$USER" -x 'leleka-inference|strata-next|leleka-daemon' >/dev/null; then echo "a stack process exists"; exit 3; fi
for p in 18766 18080 8081 8090; do ss -ltn "sport = :$p" 2>/dev/null | grep -q LISTEN && { echo "port $p in use"; exit 3; }; done
export LD_LIBRARY_PATH=$CUBLAS:$HOME/cuda-toolkits/13.2.2/lib64:${LD_LIBRARY_PATH:-}
{ date -u +%FT%TZ; uname -r; nvidia-smi --query-gpu=name,driver_version,power.limit --format=csv,noheader; free -g | sed -n 2p; uptime; $CODEX --version; sha256sum "$CODEX" "$PAD"; } | tee "$RUN/host.txt"

smoke_check() {  # same arguments as run_cells: one smoke-mini cell; the first request must carry the pad (>= 120k input tokens)
  local arm=$1 var=$2 url=$3 model=$4 elog=$5 key=$6 n
  CELL=$RUN/$arm/smoke-mini-r0
  mkdir -p "$RUN/$arm"
  E2E_API_KEY=${key:-none} CLD_CODEX=$CODEX timeout 1500 python3 -I "$Q/codex/delta/cell.py" --cell-dir "$CELL" --variant "$var" --task smoke-mini --rep 0     --tasks-root "$TASKS_ROOT" --upstream "$url" --upstream-model "$model" --codex-bin "$CODEX" --wall-limit 900 --max-rounds 60     --engine-log "$elog" --active-dir "$RUN/active-$arm" --agents-md "$PAD" --config-extra "$CONFIG_EXTRA" >"$CELL.out" 2>&1
  n=$(python3 -I -c "
import json,sys
r=[json.loads(l) for l in open('$CELL/proxy/rounds.jsonl')]
r=[x for x in r if str(x.get('path','')).endswith('/responses')]
print((r[0].get('resp') or {}).get('input_tokens') or 0 if r else 0, len(r))" 2>/dev/null)
  log "smoke $arm: first request input tokens / requests: $n; $(tail -1 "$CELL.out" | cut -c1-160)"
  [ "${n%% *}" -ge 120000 ] 2>/dev/null
}

run_cells() {  # $1 arm label, $2 variant label, $3 upstream url, $4 upstream model, $5 engine log, $6 api key ('' = none)
  local arm=$1 var=$2 url=$3 model=$4 elog=$5 key=$6 rep task t1 rc
  mkdir -p "$RUN/$arm"
  for rep in $REPS; do
    for task in $TASKS; do
      CELL=$RUN/$arm/$task-r$rep
      t1=$(date +%s)
      E2E_API_KEY=${key:-none} CLD_CODEX=$CODEX timeout $((WALL + 900)) python3 -I "$Q/codex/delta/cell.py" --cell-dir "$CELL" --variant "$var" --task "$task" --rep "$rep" \
        --tasks-root "$TASKS_ROOT" --upstream "$url" --upstream-model "$model" --codex-bin "$CODEX" --wall-limit "$WALL" --max-rounds "$ROUNDS" \
        --engine-log "$elog" --active-dir "$RUN/active-$arm" --agents-md "$PAD" --config-extra "$CONFIG_EXTRA" >"$CELL.out" 2>&1; rc=$?
      log "cell $arm $task r$rep rc=$rc $(( $(date +%s) - t1 )) s: $(tail -1 "$CELL.out" | cut -c1-200)"
      python3 -I - "$CELL" <<'PY'
import json, os, sys
d = sys.argv[1]
try:
    c = json.load(open(os.path.join(d, "cell.json")))
    r = [json.loads(l) for l in open(os.path.join(d, "proxy", "rounds.jsonl"))]
    rounds = [x for x in r if str(x.get("path", "")).endswith("/responses")]
    print("   accepted=%s termination=%s wall=%.0fs requests=%d first_input_tokens=%s last_input_tokens=%s" % (
        c.get("accepted"), c.get("termination"), c.get("wall_s", 0), len(rounds),
        (rounds[0].get("resp") or {}).get("input_tokens") if rounds else None, (rounds[-1].get("resp") or {}).get("input_tokens") if rounds else None))
except Exception as e:
    print("   (no summary: %s)" % e)
PY
    done
  done
}

if [ "$MODE" = ours ]; then
  # ---- the release package, unpacked once; one `leleka up --foreground` per arm --------------------------------------------------------------
  TARBALL=${QC_TARBALL:-/data/leleka-e2e/release-5090/leleka-0.1.0-17e372944279-5090-linux-x86_64.tar.xz}
  mkdir -p "$RUN/pkg" && tar -xJf "$TARBALL" -C "$RUN/pkg" --strip-components=1 || { echo "unpack failed"; exit 5; }
  P=$RUN/pkg; BIN=$P/bin
  ( cd "$P" && sha256sum --quiet -c SHA256SUMS && echo "SHA256SUMS ok" ); "$BIN/leleka" version | tee "$RUN/version.txt"
  AS=$RUN/assets; mkdir -p "$AS/data"
  ln -s "$A/model" "$AS/model"; ln -s "$A/tokenizer-assets" "$AS/tokenizer-assets"; ln -s "$A/qwen-iq3-s-l2-v4.kar" "$AS/qwen-iq3-s-l2-v4.kar"
  cp "$A/qwen-iq3-s-l2-v4.kar.provenance.json" "$AS/qwen-iq3-s-l2-v4.kar.provenance.json"
  cp -al "$A/data/iq3_s" "$AS/data/iq3_s"; cp -al "$A/data/mtp-rt" "$AS/data/mtp-rt"
  ST=$RUN/state; PFX=$RUN/prefix
  COMMON="--assets $AS --state-dir $ST --prefix $PFX --bin-src $BIN --cublas-dir $CUBLAS --trust-archive --kar-fd $FD"
  timeout 3000 "$BIN/leleka" up --mode none $COMMON >"$RUN/up-prepare.txt" 2>&1; log "up --mode none rc=$?"
  [ -f "$ST/leleka.json" ] || { echo "up did not prepare the state"; tail -20 "$RUN/up-prepare.txt"; exit 6; }
  for ARM in ${QC_ARMS:-reply off}; do
    FLAGS=""
    # QC_ARM_PROFILE_SET="K=V K2=V2": the arm runs a profile = the package profile with these engine_env keys set (QC_ARM_PROFILE_OFF drops keys): the built-in profile overrides the shell env since pkg-s14
    if [ -n "${QC_ARM_PROFILE_SET:-}${QC_ARM_PROFILE_OFF:-}" ]; then
      "$BIN/leleka" profiles show "${QC_PROFILE_NAME:-rtx5090-32g}" | PROF_OFF="${QC_ARM_PROFILE_OFF:-}" PROF_SET="${QC_ARM_PROFILE_SET:-}" python3 -I -c 'import json,os,sys; p=json.load(sys.stdin); e=p["engine_env"]; [e.pop(k,None) for k in os.environ["PROF_OFF"].split()]; [e.__setitem__(*kv.split("=",1)) for kv in os.environ["PROF_SET"].split()]; json.dump(p,open(sys.argv[1],"w"),indent=1)' "$RUN/arm-profile.json" && FLAGS="--profile $RUN/arm-profile.json" || { echo "arm profile failed"; exit 6; }
      log "arm profile: off=[${QC_ARM_PROFILE_OFF:-}] set=[${QC_ARM_PROFILE_SET:-}]"
    fi
    # `leleka up` has no --prefix-cache-tail flag: the off arm switches the tail with `leleka reconfigure` once the engine is up (below)
    CAPENV=""; [ "${QC_CAPTURE:-0}" = 1 ] && [ "$ARM" = reply ] && { mkdir -p "$RUN/capture-$ARM"; CAPENV="$RUN/capture-$ARM"; }
    ST_ARM=$RUN/$ARM; mkdir -p "$ST_ARM/stack"
    log "arm $ARM: leleka up --foreground $FLAGS capture=[$CAPENV]"
    t0=$(date +%s)
    env ${CAPENV:+LELEKA_CAPTURE_DIR=$CAPENV} setsid "$BIN/leleka" up --foreground $COMMON --timeout-s 1800 $FLAGS >"$ST_ARM/stack/up-foreground.txt" 2>&1 &
    SUP_PID=$!
    ready=0
    for _ in $(seq 1 700); do
      if "$PFX/bin/leleka" status --state-dir "$ST" >/dev/null 2>&1; then ready=1; break; fi
      kill -0 "$SUP_PID" 2>/dev/null || break
      sleep 3
    done
    if [ $ready != 1 ]; then log "arm $ARM NOT READY after $(( $(date +%s) - t0 )) s"; tail -20 "$ST_ARM/stack/up-foreground.txt" | cut -c1-240; stop_stack; continue; fi
    log "arm $ARM ready after $(( $(date +%s) - t0 )) s"
    if [ "$ARM" = off ]; then
      "$PFX/bin/leleka" reconfigure --state-dir "$ST" --prefix-cache-tail off >"$ST_ARM/stack/reconfigure.txt" 2>&1; log "arm off: reconfigure --prefix-cache-tail off rc=$?"
      cat "$ST_ARM/stack/reconfigure.txt" | head -5 | cut -c1-200
    fi
    "$PFX/bin/leleka" status --state-dir "$ST" >"$ST_ARM/stack/status.txt" 2>&1; "$PFX/bin/leleka" status --state-dir "$ST" --json >"$ST_ARM/stack/status.json" 2>&1
    "$PFX/bin/leleka" verify --quick --state-dir "$ST" --assets "$AS" >"$ST_ARM/stack/verify-quick.txt" 2>&1
    grep -iE "tail|prefix" "$ST_ARM/stack/status.txt" | head -5 | cut -c1-200
    KEY=$(cat "$ST/api-key")
    smoke_check "$ARM" "Q-$ARM" http://127.0.0.1:8081 qwen-iq3 "$ST/logs/engine.log" "$KEY" || { log "arm $ARM: the pad did not reach the engine (or the smoke cell failed): skipping the arm"; stop_stack; continue; }
    run_cells "$ARM" "Q-$ARM" http://127.0.0.1:8081 qwen-iq3 "$ST/logs/engine.log" "$KEY"
    cp "$ST/logs/engine.log" "$ST_ARM/stack/engine.log" 2>/dev/null; cp "$ST/logs/requests.log" "$ST_ARM/stack/requests.log" 2>/dev/null
    "$PFX/bin/leleka" verify --quick --state-dir "$ST" --assets "$AS" >"$ST_ARM/stack/verify-quick-end.txt" 2>&1
    stop_stack
    log "arm $ARM stack stopped"
    sleep 20
  done
else
  # ---- vanilla Strata 0.2.6 (launcher + engine 0.1.50), both lossy defaults off, state redirected into the run directory -----------------------------
  ARM=vanilla; ST_ARM=$RUN/$ARM; mkdir -p "$ST_ARM/stack"
  export XDG_CONFIG_HOME=$ST_ARM/stack/xdg-config XDG_STATE_HOME=$ST_ARM/stack/xdg-state
  mkdir -p "$XDG_CONFIG_HOME/strata" "$XDG_STATE_HOME"; cp ~/.config/strata/settings.json "$XDG_CONFIG_HOME/strata/"
  export STRATA_ROUTE_TAIL_SKIP=0 STRATA_PREFILL_CPU_SHARE=0
  unset STRATA_DECODE_TIMING STRATA_VERIFY_PROFILE
  S=$HOME/work/vanilla-strata/control/bin/strata
  { sha256sum "$HOME/.local/share/strata/components/engine/0.1.50-linux-x86_64-cuda-cuda13/strata"; cat "$HOME/work/vanilla-strata/control/VERSION" "$HOME/work/vanilla-strata/control/COMMIT" 2>/dev/null; env | grep -E '^STRATA_' | sort; } >"$ST_ARM/stack/env.txt"
  cd "$HOME/work/vanilla-strata/control"
  t0=$(date +%s)
  timeout 2400 "$S" launch --model iq3_s --family qwen --model-path "$A/model" --context 256k --kv int8 --vision off --parallel 1 --tune skip --access local --port 8090 --no-api-key --no-tui --yes >"$ST_ARM/stack/launch.out" 2>&1
  log "vanilla launch rc=$? ready after $(( $(date +%s) - t0 )) s"
  if curl -fs http://127.0.0.1:8090/v1/models >"$ST_ARM/stack/models.json"; then
    MODEL=$(python3 -c "import json;print(json.load(open('$ST_ARM/stack/models.json'))['data'][0]['id'])")
    smoke_check "$ARM" "Q-vanilla" http://127.0.0.1:8090 "$MODEL" "$XDG_STATE_HOME/strata/launch/iq3_s-256k.engine.log" "" || log "vanilla: smoke cell failed or the pad was not in the first request: continuing anyway"
    run_cells "$ARM" "Q-vanilla" http://127.0.0.1:8090 "$MODEL" "$XDG_STATE_HOME/strata/launch/iq3_s-256k.engine.log" ""
    cp "$XDG_STATE_HOME/strata/launch/iq3_s-256k.engine.log" "$ST_ARM/stack/engine.log" 2>/dev/null
  else
    log "vanilla did not become ready"
  fi
  "$S" launch --stop >>"$ST_ARM/stack/launch.out" 2>&1
  sleep 8
fi
log "done"
