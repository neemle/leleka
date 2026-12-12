#!/usr/bin/env bash
# One arm of the Qwen4-35B-A3B agent-load test on native Windows (Git Bash): the production stack (leleka-inference +
# leleka-daemon + leleka-api) on this machine, bound to 127.0.0.1; Codex and the HRMS driver on a Linux host that reaches it
# through a reverse ssh tunnel. No firewall or power setting is changed. Test tooling, never builds.
#
#   run-q4-win.sh A|B|dry RUN_NAME        A = MTP on (product default), B = target-only, dry = stack up and one request
#
# Environment:
#   Q4W_ROOT     working folder of the runs, for example the session scratchpad (required, C:/ form)
#   Q4W_BIN      folder with leleka-inference.exe leleka-daemon.exe leleka-cli.exe leleka-api.exe (default $Q4W_ROOT/target/release)
#   Q4_DIR       folder with the two GGUF shards and mtp-rt/ (required, C:/ form)
#   Q4_DLL_DIRS  folder with the cuBLAS DLLs (required, Windows form)
#   Q4_REMOTE    ssh host that runs Codex (default rnr5090)
#   Q4_CAP_S     wall-time cap of the Codex session (default 28800)
#   Q4_CONTEXT   launch context (default 262144)
#   Q4_GPU_BUDGET  --gpu-budget bytes (default 30064771072; the engine places within the card)
#   Q4_ENGINE_ARGS extra leleka-inference arguments
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ARM=${1:?A, B or dry}
RUN=${2:?run name}
case "$ARM" in A|B|dry) ;; *) echo "arm must be A, B or dry" >&2; exit 2 ;; esac
ROOT=${Q4W_ROOT:?Q4W_ROOT}
BIN=${Q4W_BIN:-$ROOT/target/release}
MODEL=${Q4_DIR:?Q4_DIR}
REMOTE=${Q4_REMOTE:-rnr5090}
CAP_S=${Q4_CAP_S:-28800}
CONTEXT=${Q4_CONTEXT:-262144}
GPU_BUDGET=${Q4_GPU_BUDGET:-30064771072}
OUT=$ROOT/runs/$RUN
RDIR=/dev/shm/q4-win/$RUN
SSH=(ssh -n -o BatchMode=yes -o ConnectTimeout=20 "$REMOTE")
S0=$MODEL/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf
S1=$MODEL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf
log() { echo "[run-q4-win $(date -u +%T)] $*" | tee -a "$OUT/run.log"; }

[ -e "$OUT" ] && { echo "refusing: $OUT exists" >&2; exit 3; }
for b in leleka-inference leleka-daemon leleka-cli leleka-api; do [ -x "$BIN/$b.exe" ] || { echo "missing $BIN/$b.exe" >&2; exit 3; }; done
[ -f "$S0" ] && [ -f "$S1" ] || { echo "no shards in $MODEL" >&2; exit 3; }
mkdir -p "$OUT/state" "$OUT/mtp-staging" "$OUT/tmp" "$OUT/bodies"

# ---- preflight: AC, free RAM, an idle GPU, no stack of ours already up ------------------------------------------------
AC=$(powershell -NoProfile -Command "(Get-CimInstance Win32_Battery).BatteryStatus" | tr -d '\r ')
FREE=$(powershell -NoProfile -Command "[int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB)" | tr -d '\r ')
[ "$AC" = 2 ] || { log "not on AC (BatteryStatus=$AC): no run"; exit 3; }
[ "$FREE" -ge 12 ] || { log "only $FREE GiB of RAM free: no run"; exit 3; }
if tasklist 2>/dev/null | grep -qi -E '^leleka-(inference|api|daemon)'; then log "a leleka process is already running: no run"; exit 3; fi
if [ -n "$(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader 2>/dev/null | grep -E '[0-9]{4,} MiB')" ]; then log "the GPU is in use: no run"; exit 3; fi
"${SSH[@]}" "test -x /home/para/work/codex-e2e/bin/codex" || { log "$REMOTE is not reachable or has no codex: no run"; exit 3; }
log "preflight ok: AC, $FREE GiB free, $(nvidia-smi --query-gpu=enforced.power.limit,temperature.gpu,pstate --format=csv,noheader)"

export TMP=$OUT/tmp TEMP=$OUT/tmp
export LELEKA_DLL_DIRS=${Q4_DLL_DIRS:?Q4_DLL_DIRS}
export LELEKA_LOG_LEGACY=1 LELEKA_SPEC_STATS=1 LELEKA_TRACE_DRIVER_ERRORS=1 RUST_BACKTRACE=1
# synthetic prompts only: the raw text of a generation that fails (a tool call that breaks its schema) goes to the API log
export STRATA_DEBUG_FAILED_OUTPUT=1
if [ "$ARM" = B ]; then export LELEKA_SPEC_ADAPTIVE=off LELEKA_SPEC=4 LELEKA_SPEC_MTP_MAX_T=1 LELEKA_SPEC_SUFFIX=0; fi
mkrand() { head -c 36 /dev/urandom | base64 | tr -d '\n=+/'; }
export LELEKA_RUNTIME_TOKEN=$(mkrand) LELEKA_GATEWAY_TOKEN=$(mkrand)
KEYFILE=$OUT/state/api-key
{ echo "arm=$ARM cap_s=$CAP_S context=$CONTEXT gpu_budget=$GPU_BUDGET started=$(date -u +%FT%TZ)"; env | grep -E '^LELEKA_(SPEC|ORIGINAL_SERVE|LOG)' | sort; } >"$OUT/arm.txt"
( cd "$BIN" && sha256sum leleka-inference.exe leleka-daemon.exe leleka-cli.exe leleka-api.exe ) >"$OUT/binaries.sha256"

PID_INF= PID_DAE= PID_API= PID_PROXY= PID_SAMPLER= PID_TUNNEL=
alive() { [ -n "$1" ] && kill -0 "$1" 2>/dev/null; }
stop_native() { # an msys pid of a native program: end it by its Windows pid
  alive "$1" || return 0
  local win
  win=$(cat "/proc/$1/winpid" 2>/dev/null)
  [ -n "$win" ] && taskkill //F //PID "$win" >/dev/null 2>&1
}
cleanup() {
  log "shutting down"
  stop_native "$PID_API"; stop_native "$PID_DAE"; stop_native "$PID_INF"
  stop_native "$PID_PROXY"; stop_native "$PID_TUNNEL"
  alive "$PID_SAMPLER" && kill "$PID_SAMPLER" 2>/dev/null
  sleep 3
  tasklist 2>/dev/null | grep -i -E '^leleka-' | sed 's/^/LEFT OVER: /' | tee -a "$OUT/run.log"
  log "GPU after stop: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
}
trap cleanup EXIT

# ---- a GPU sample every 5 s, stamped in UTC, written as it happens ----------------------------------------------------
echo "utc,enforced_limit_w,power_w,temp_c,vram_mib,sm_mhz,mem_mhz,pstate,util_pct" >"$OUT/gpu.csv"
( while true; do
    echo "$(date -u +%FT%TZ),$(nvidia-smi --query-gpu=enforced.power.limit,power.draw,temperature.gpu,memory.used,clocks.sm,clocks.mem,pstate,utilization.gpu --format=csv,noheader,nounits | tr -d ' \r')"
    sleep 5
  done >>"$OUT/gpu.csv" ) &
PID_SAMPLER=$!

# ---- tokenizer assets, configs, engine, daemon, typed load, API -------------------------------------------------------
TOK=$OUT/tokenizer-assets
"$BIN/leleka-api.exe" model extract-tokenizer "$S0" --output "$TOK" >"$OUT/extract-tokenizer.log" 2>&1 || { log "extract-tokenizer failed: $(tail -3 "$OUT/extract-tokenizer.log")"; exit 4; }
"$BIN/leleka-api.exe" api-key init --file "$KEYFILE" >"$OUT/api-key-init.log" 2>&1 || { log "api-key init failed: $(cat "$OUT/api-key-init.log")"; exit 4; }
python -I "$HERE/q4_stack_config.py" "$OUT/state" "$KEYFILE" "$TOK/tokenizer" --context "$CONTEXT" || exit 4
T_LOAD=$(date +%s)
log "starting leleka-inference (arm $ARM)"
# shellcheck disable=SC2086
"$BIN/leleka-inference.exe" --listen 127.0.0.1:18766 --token-env LELEKA_RUNTIME_TOKEN --shard0 "$S0" --shard1 "$S1" \
  --gpu 0 --gpu-budget "$GPU_BUDGET" --context-tokens "$CONTEXT" --mtp-pack "$MODEL/mtp-rt" --mtp-staging "$OUT/mtp-staging" \
  --backend-mode original --expert-source mapped ${Q4_ENGINE_ARGS:-} >"$OUT/inference.log" 2>&1 </dev/null &
PID_INF=$!
sleep 3
alive "$PID_INF" || { log "leleka-inference died at startup: $(tail -5 "$OUT/inference.log")"; exit 5; }
"$BIN/leleka-daemon.exe" --config "$OUT/state/daemon.json" >"$OUT/daemon.log" 2>&1 </dev/null &
PID_DAE=$!
sleep 2
alive "$PID_DAE" || { log "leleka-daemon died at startup: $(tail -5 "$OUT/daemon.log")"; exit 5; }
"$BIN/leleka-cli.exe" --config "$OUT/state/daemon.json" load-mtp qwen4-35b qwen4exp-native-mtp-v1 >"$OUT/load.log" 2>&1
ready=0
for _ in $(seq 1 360); do
  st=$("$BIN/leleka-cli.exe" --config "$OUT/state/daemon.json" status 2>&1)
  if echo "$st" | grep -Eq '"model_ready" *: *true'; then ready=1; break; fi
  alive "$PID_INF" || break
  grep -q '^leleka-load phase=' "$OUT/inference.log" 2>/dev/null && break
  sleep 5
done
[ "$ready" = 1 ] || { log "model did not become ready: $(head -c 600 "$OUT/load.log")"; grep -E '^leleka-(load|serve)|class=|panicked' "$OUT/inference.log" | head -20 | tee -a "$OUT/run.log"; exit 5; }
log "model ready after $(( $(date +%s) - T_LOAD )) s"
"$BIN/leleka-api.exe" serve --config "$OUT/state/strata.json" >"$OUT/leleka-api.log" 2>&1 </dev/null &
PID_API=$!
"$BIN/leleka-api.exe" wait-ready --url http://127.0.0.1:8081 --model qwen4-35b --key-file "$KEYFILE" --timeout-s 300 >"$OUT/wait-ready.log" 2>&1 \
  || { log "leleka-api never became ready: $(tail -5 "$OUT/wait-ready.log") $(tail -10 "$OUT/leleka-api.log")"; exit 6; }
log "leleka-api ready; gpu $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
python -u "$HERE/record_proxy.py" 8082 8081 "$OUT/bodies" >"$OUT/record-proxy.log" 2>&1 </dev/null &
PID_PROXY=$!
sleep 1
alive "$PID_PROXY" || { log "record proxy died: $(cat "$OUT/record-proxy.log")"; exit 6; }

if [ "$ARM" = dry ]; then
  T0=$(date +%s%N)
  # the key goes to curl through a header file, not the command line
  printf 'authorization: Bearer %s\n' "$(cat "$KEYFILE")" >"$OUT/tmp/auth-header"
  curl -sS -m 600 http://127.0.0.1:8082/v1/responses -H "@$OUT/tmp/auth-header" -H 'content-type: application/json' \
    -d '{"model":"qwen4-35b","input":"Reply with the single word: ready","max_output_tokens":64,"stream":false}' >"$OUT/dry-response.json"
  rm -f "$OUT/tmp/auth-header"
  log "dry request took $(( ($(date +%s%N) - T0) / 1000000 )) ms: $(head -c 700 "$OUT/dry-response.json")"
  exit 0
fi

# ---- tunnel and remote driver -----------------------------------------------------------------------------------------
ssh -N -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=4 \
  -R 127.0.0.1:18082:127.0.0.1:8082 "$REMOTE" >"$OUT/tunnel.log" 2>&1 </dev/null &
PID_TUNNEL=$!
sleep 6
alive "$PID_TUNNEL" || { log "tunnel failed: $(cat "$OUT/tunnel.log")"; exit 7; }
code=$("${SSH[@]}" "curl -s -o /dev/null -w '%{http_code}' -m 20 http://127.0.0.1:18082/v1/models")
log "tunnel check from $REMOTE: HTTP $code"
case "$code" in 200|401) ;; *) log "the tunnel does not reach leleka-api"; exit 7 ;; esac
"${SSH[@]}" "test ! -e $RDIR && mkdir -p -m 700 $RDIR/h" || { log "cannot create $RDIR (or it exists)"; exit 7; }
scp -q -o BatchMode=yes "$HERE/run-q4-remote-driver.sh" "$HERE/hrms_driver.py" "$HERE/hrms_acceptance.py" "$HERE/hrms_acceptance_phase2.py" \
  "$HERE/prompt-hrms.txt" "$HERE/prompt-hrms-phase2.txt" "$HERE/config.toml.tmpl" "$REMOTE:$RDIR/h/" || { log "copy of the harness failed"; exit 7; }
scp -q -o BatchMode=yes "$KEYFILE" "$REMOTE:$RDIR/api-key" || { log "copy of the test key failed"; exit 7; }
# a Windows checkout may carry CRLF line ends: the Linux host gets LF
"${SSH[@]}" "sed -i 's/\r\$//' $RDIR/h/* $RDIR/api-key" || { log "line-end conversion failed"; exit 7; }
"${SSH[@]}" "chmod 600 $RDIR/api-key; (setsid nohup bash $RDIR/h/run-q4-remote-driver.sh $RDIR $CAP_S http://127.0.0.1:18082 >$RDIR/remote.log 2>&1 </dev/null &)" || { log "remote driver did not start"; exit 7; }
log "Codex session started on $REMOTE (cap ${CAP_S}s)"

# ---- watch: the local stack, the tunnel, the remote driver; evidence comes home every round ---------------------------
sync_evidence() {
  "${SSH[@]}" "cd $RDIR && ls driver.log turns.jsonl codex-events.jsonl codex.err remote.log driver.done codex-version.txt acceptance-turn* 2>/dev/null | tar cf - -T -" 2>/dev/null | tar xf - -C "$OUT" 2>/dev/null
}
misses=0 round=0 why=
while true; do
  sleep 30
  round=$((round + 1))
  alive "$PID_INF" || { why="leleka-inference exited"; break; }
  alive "$PID_API" || { why="leleka-api exited"; break; }
  alive "$PID_DAE" || { why="leleka-daemon exited"; break; }
  alive "$PID_TUNNEL" || { why="the ssh tunnel dropped"; break; }
  grep -q 'stack lost an owner' "$OUT/inference.log" && { why="the engine lost its stack"; break; }
  if state=$("${SSH[@]}" "test -e $RDIR/driver.done && echo done || echo running"); then misses=0; else misses=$((misses + 1)); fi
  [ "$misses" -ge 2 ] && { why="ssh to $REMOTE dropped"; break; }
  [ "${state:-}" = done ] && { why="the driver finished"; break; }
  [ $((round % 2)) = 0 ] && sync_evidence
  if [ $((round % 4)) = 0 ]; then
    log "requests $(grep -c 'engine request ' "$OUT/inference.log") failed $(grep -c 'request failed: class=' "$OUT/inference.log") last $(grep 'engine request ' "$OUT/inference.log" | tail -1 | grep -o -E 'ptok=[0-9]+ ctok=[0-9]+ otok=[0-9]+|pf_tps=[0-9.]+ dec_tps=[0-9.]+' | tr '\n' ' ') gpu $(tail -1 "$OUT/gpu.csv" | cut -d, -f2-5)"
  fi
done
log "stopping: $why"
[ "$why" = "the ssh tunnel dropped" ] || sync_evidence
if [ "$why" != "the driver finished" ] && [ "$why" != "ssh to $REMOTE dropped" ]; then
  # the bracket keeps pkill's own shell out of the match
  "${SSH[@]}" "pkill -TERM -f '$RDIR/[h]/' ; pkill -TERM -f '[c]odex exec .*$RDIR'; true"
fi
"${SSH[@]}" "cd $RDIR && tar cf - --exclude=codex-home --exclude=tmp --exclude=pycache --exclude=api-key --exclude=h workspace 2>/dev/null" | tar xf - -C "$OUT" 2>/dev/null
exit 0
