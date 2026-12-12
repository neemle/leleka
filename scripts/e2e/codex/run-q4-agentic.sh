#!/usr/bin/env bash
# One arm of the Qwen4-35B-A3B agent-load test: start the production stack (leleka-inference + leleka-daemon + leleka-api), let the
# Codex CLI build the HRMS of prompt-hrms.txt under a wall-time cap, stop the stack, write the report. Test tooling, never builds.
#
#   run-q4-agentic.sh A|B|dry        A = MTP on (default policy), B = target-only, dry = stack up, one request; takes /dev/shm/q4-gpu.lock itself
#
# Everything is written under Q4_ROOT (default /dev/shm/q4-agentic), nothing to /data. Environment:
#   Q4_BIN        directory with leleka-inference leleka-daemon leleka-cli leleka-api   (default $Q4_ROOT/bin)
#   Q4_OUT        output directory of this arm                                           (default $Q4_ROOT/runs/<arm>-<utc>)
#   Q4_DIR        directory with the two GGUF shards and mtp-rt/                         (default /data/leleka-e2e/models/qwen4-35b)
#   Q4_CAP_S      wall-time cap of the Codex session in seconds                          (default 3600)
#   Q4_CONTEXT    --context-tokens of the engine and max_context of the API              (default 262144; the engine refuses what does not fit)
#   Q4_GPU_BUDGET --gpu-budget bytes of the engine                                       (default 30064771072 = 28 GiB)
#   CODEX_BIN     the Codex binary                                                       (default /home/para/work/codex-e2e/bin/codex)
#   CODEX_EFFORT  model_reasoning_effort of the Codex config                             (default low)
#   Q4_ENGINE_ARGS extra leleka-inference arguments
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ARM=${1:?A, B or dry}
Q4_ROOT=${Q4_ROOT:-/dev/shm/q4-agentic}
BIN=${Q4_BIN:-$Q4_ROOT/bin}
OUT=${Q4_OUT:-$Q4_ROOT/runs/$ARM-$(date -u +%Y%m%dT%H%M%SZ)}
Q4_DIR=${Q4_DIR:-/data/leleka-e2e/models/qwen4-35b}
CAP_S=${Q4_CAP_S:-3600}
CONTEXT=${Q4_CONTEXT:-262144}
GPU_BUDGET=${Q4_GPU_BUDGET:-30064771072}
CODEX_BIN=${CODEX_BIN:-/home/para/work/codex-e2e/bin/codex}
EFFORT=${CODEX_EFFORT:-low}
STATE=$OUT/state
log() { echo "[run-q4-agentic $(date -u +%T)] $*"; }
case "$ARM" in A|B|dry) ;; *) echo "arm must be A, B or dry" >&2; exit 2 ;; esac
case "$OUT" in /dev/shm/*) ;; *) echo "refusing: Q4_OUT must be under /dev/shm (nothing is written to /data)" >&2; exit 3 ;; esac
for b in leleka-inference leleka-daemon leleka-cli leleka-api; do [ -x "$BIN/$b" ] || { echo "missing $BIN/$b" >&2; exit 3; }; done
[ -f "$Q4_DIR/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf" ] || { echo "no shards in $Q4_DIR" >&2; exit 3; }
# the shared GPU lock (the speed agent's batches hold it too): wait for it here, hold it for the whole arm; the children do not inherit it
exec 9>>/dev/shm/q4-gpu.lock
log "waiting for /dev/shm/q4-gpu.lock"
flock 9
log "holding /dev/shm/q4-gpu.lock"
if pgrep -u "$USER" -f '/leleka-(inference|api|daemon) ' >/dev/null; then
  echo "refusing to start: a stack process of this user is already running" >&2; pgrep -a -u "$USER" -f '/leleka-(inference|api|daemon) ' >&2; exit 3
fi
if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ]; then
  echo "refusing to start: something else already uses the GPU" >&2; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader >&2; exit 3
fi
for p in 18766 18080 8081 8082; do
  if ss -ltn "sport = :$p" 2>/dev/null | grep -q LISTEN; then echo "port $p is in use" >&2; exit 3; fi
done
umask 077
mkdir -p "$OUT" "$STATE" "$OUT/mtp-staging" "$OUT/tmp"
chmod 700 "$OUT/mtp-staging"
export TMPDIR=$OUT/tmp

# ---- environment: the recipe of the Qwen4 smoke runs, the serve path's own switches ---------------------------------
export LD_LIBRARY_PATH=$HOME/cuda-toolkits/cublas-12.9.1.4/lib:$HOME/cuda-toolkits/13.2.2/lib64:${LD_LIBRARY_PATH:-}
export LELEKA_ORIGINAL_SERVE_GGUF_PLE=1 LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS=${LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS:-auto}
export LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=0 LELEKA_ORIGINAL_SERVE_SEED=0
export LELEKA_SPEC_STATS=1 LELEKA_LOG_LEGACY=1 RUST_BACKTRACE=1
# synthetic prompts only: the raw text of a generation that fails (a tool call that breaks its schema) goes to the API log
export STRATA_DEBUG_FAILED_OUTPUT=1
if [ "$ARM" = B ]; then
  # target-only: the adaptive window off, one row per round, no suffix drafter (record da64d861)
  export LELEKA_SPEC_ADAPTIVE=off LELEKA_SPEC=4 LELEKA_SPEC_MTP_MAX_T=1 LELEKA_SPEC_SUFFIX=0
fi
mkrand() { head -c 36 /dev/urandom | base64 | tr -d '\n'; }
export LELEKA_RUNTIME_TOKEN=$(mkrand) LELEKA_GATEWAY_TOKEN=$(mkrand)
KEYFILE=$STATE/api-key
"$BIN/leleka-api" api-key init --file "$KEYFILE" >/dev/null 2>"$OUT/api-key-init.err" || { log "api-key init failed"; cat "$OUT/api-key-init.err"; exit 4; }
chmod 600 "$KEYFILE"
{ echo "arm=$ARM cap_s=$CAP_S context=$CONTEXT gpu_budget=$GPU_BUDGET effort=$EFFORT started=$(date -u +%FT%TZ)"; env | grep -E '^LELEKA_(SPEC|ORIGINAL_SERVE|LOG)' | sort; } >"$OUT/arm.txt"
sha256sum "$BIN"/leleka-* | tee "$OUT/binaries.sha256" >/dev/null

PID_INF= PID_DAE= PID_API= PID_SAMPLER= PID_PROXY=
alive() { [ -n "$1" ] && kill -0 "$1" 2>/dev/null; }
stop_one() { # name pid grace
  local name=$1 pid=$2 grace=$3
  alive "$pid" || return 0
  kill -INT "$pid" 2>/dev/null
  for _ in $(seq 1 "$grace"); do alive "$pid" || break; sleep 1; done
  if alive "$pid"; then log "LEAK: $name ($pid) ignored SIGINT for ${grace}s, killing"; kill -KILL "$pid" 2>/dev/null; echo "$name ignored SIGINT" >>"$OUT/defects.txt"; fi
}
cleanup() {
  log "shutting down"
  [ -n "$PID_SAMPLER" ] && kill "$PID_SAMPLER" 2>/dev/null
  [ -n "$PID_PROXY" ] && kill "$PID_PROXY" 2>/dev/null
  stop_one leleka-api "$PID_API" 30
  stop_one leleka-daemon "$PID_DAE" 30
  stop_one leleka-inference "$PID_INF" 120
  sleep 2
  pgrep -a -u "$USER" -f '/leleka-(inference|api|daemon) ' | sed 's/^/LEFT OVER: /'
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | sed 's/^/GPU APP LEFT: /'
}
trap cleanup EXIT

# ---- tokenizer assets (CPU, reads the shard header) ---------------------------------------------------------------
TOK=$OUT/tokenizer-assets
"$BIN/leleka-api" model extract-tokenizer "$Q4_DIR/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf" --output "$TOK" >"$OUT/extract-tokenizer.log" 2>&1 \
  || { log "extract-tokenizer failed"; tail -5 "$OUT/extract-tokenizer.log"; exit 4; }
python3 -I "$HERE/q4_stack_config.py" "$STATE" "$KEYFILE" "$TOK/tokenizer" --context "$CONTEXT" || exit 4

# ---- engine, daemon, typed load, API -------------------------------------------------------------------------------
log "starting leleka-inference (arm $ARM)"
# shellcheck disable=SC2086
"$BIN/leleka-inference" --listen 127.0.0.1:18766 --token-env LELEKA_RUNTIME_TOKEN \
  --shard0 "$Q4_DIR/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf" --shard1 "$Q4_DIR/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf" \
  --gpu 0 --gpu-budget "$GPU_BUDGET" --context-tokens "$CONTEXT" \
  --mtp-pack "$Q4_DIR/mtp-rt" --mtp-staging "$OUT/mtp-staging" --backend-mode original --expert-source mapped ${Q4_ENGINE_ARGS:-} \
  >"$OUT/inference.log" 2>&1 9>&- &
PID_INF=$!
sleep 3
alive "$PID_INF" || { log "leleka-inference died at startup"; tail -20 "$OUT/inference.log"; exit 5; }
"$BIN/leleka-daemon" --config "$STATE/daemon.json" >"$OUT/daemon.log" 2>&1 9>&- &
PID_DAE=$!
sleep 2
alive "$PID_DAE" || { log "leleka-daemon died at startup"; tail -20 "$OUT/daemon.log"; exit 5; }
T_LOAD=$(date +%s)
log "load-mtp: $("$BIN/leleka-cli" --config "$STATE/daemon.json" load-mtp qwen4-35b qwen4exp-native-mtp-v1 2>&1 | tr '\n' ' ' | sed 's/"operation_id":"[^"]*",//')"
ready=0
for _ in $(seq 1 360); do
  st=$("$BIN/leleka-cli" --config "$STATE/daemon.json" status 2>&1)
  if echo "$st" | grep -Eq '"model_ready" *: *true'; then ready=1; break; fi
  alive "$PID_INF" || { log "leleka-inference died during load"; tail -30 "$OUT/inference.log"; exit 5; }
  if grep -q '^leleka-load phase=' "$OUT/inference.log" 2>/dev/null; then
    log "load failed:"; grep -E '^leleka-(load|serve)' "$OUT/inference.log" | head -10; exit 5
  fi
  sleep 5
done
[ "$ready" = 1 ] || { log "model did not become ready in 1800 s"; echo "$st" | head -20; tail -30 "$OUT/inference.log"; exit 5; }
LOAD_S=$(( $(date +%s) - T_LOAD ))
log "model ready after ${LOAD_S}s"; echo "load_seconds=$LOAD_S" >"$OUT/load.txt"
"$BIN/leleka-api" serve --config "$STATE/strata.json" >"$OUT/leleka-api.log" 2>&1 9>&- &
PID_API=$!
"$BIN/leleka-api" wait-ready --url http://127.0.0.1:8081 --model qwen4-35b --key-file "$KEYFILE" --timeout-s 180 >"$OUT/wait-ready.log" 2>&1 \
  || { log "leleka-api never became ready"; tail -20 "$OUT/wait-ready.log"; tail -30 "$OUT/leleka-api.log"; exit 6; }
log "leleka-api ready; rss inference $(awk '/VmRSS/{print int($2/1024)" MiB"}' /proc/$PID_INF/status), gpu $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
bash "$HERE/../sample_env.sh" "$OUT/env.tsv" 30 "inference=$PID_INF" "api=$PID_API" "daemon=$PID_DAE" >/dev/null 2>&1 &
PID_SAMPLER=$!

# ---- client ---------------------------------------------------------------------------------------------------------
if [ "$ARM" = dry ]; then
  log "dry run: one plain Responses request"
  KEY=$(cat "$KEYFILE")
  T0=$(date +%s%N)
  curl -sS -m 300 http://127.0.0.1:8081/v1/responses -H "authorization: Bearer $KEY" -H 'content-type: application/json' \
    -d '{"model":"qwen4-35b","input":"Reply with the single word: ready","max_output_tokens":64,"stream":false}' >"$OUT/dry-response.json"
  log "dry request took $(( ($(date +%s%N) - T0) / 1000000 )) ms: $(head -c 600 "$OUT/dry-response.json")"
  exit 0
fi
WS=$OUT/workspace
export CODEX_HOME=$OUT/codex-home E2E_API_KEY
E2E_API_KEY=$(cat "$KEYFILE")
rm -rf "$WS" "$CODEX_HOME"; mkdir -p "$WS" "$CODEX_HOME"; chmod 700 "$CODEX_HOME"
sed -e "s|@MODEL@|qwen4-35b|" -e "s|@BASE_URL@|http://127.0.0.1:8082|" -e "s|@EFFORT@|$EFFORT|" "$HERE/config.toml.tmpl" >"$CODEX_HOME/config.toml"
# every request body of the session is kept byte for byte (OUT/bodies), so a failed request can be replayed against leleka-api
python3 -u "$HERE/record_proxy.py" 8082 8081 "$OUT/bodies" >"$OUT/record-proxy.log" 2>&1 9>&- &
PID_PROXY=$!
sleep 1
alive "$PID_PROXY" || { log "record proxy died"; cat "$OUT/record-proxy.log"; exit 6; }
"$CODEX_BIN" --version | tee "$OUT/codex-version.txt"
sha256sum "$HERE/prompt-hrms.txt" "$HERE/prompt-hrms-phase2.txt" "$HERE/hrms_acceptance.py" "$HERE/hrms_acceptance_phase2.py" "$HERE/hrms_driver.py" >"$OUT/harness.sha256"
log "Codex session starts (cap ${CAP_S}s)"
python3 -u "$HERE/hrms_driver.py" --codex "$CODEX_BIN" --workspace "$WS" --out "$OUT" --prompt "$HERE/prompt-hrms.txt" --prompt2 "$HERE/prompt-hrms-phase2.txt" \
  --acceptance "$HERE/hrms_acceptance.py" --cap-s "$CAP_S" 2>&1 | tee "$OUT/driver.log"
log "session finished"
python3 "$HERE/agentic_report.py" "$OUT" --json "$OUT/report.json" 2>&1 | tee "$OUT/report.txt"
