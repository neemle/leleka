#!/usr/bin/env bash
# Orchestrator sub-agent smoke job (docs/experiments/orchestrator-subagents-smoke.md). Test tooling, never in serving. Runs ON the 5090 server inside a holder
# job (inherits the sealed KAR memfd), derived from cmp_codex_job_profile.sh (arm "ours" only): the release package, `leleka up --foreground --kar-fd`,
# shipped configuration, the cell runner of the Codex comparison (logging proxy, temperature 0, real Codex CLI 0.163.0, task acceptance).
#
# ONE BLOCK = one stack start, then three cells: the warm-up (smoke-mini), the ORCHESTRATOR cell (nestng-crm-orch: Codex told to spawn a backend and a frontend
# sub-agent, `features.multi_agent = true`, `agents.max_threads = 3`) and, when CMP_CONTROL=1, the single-agent CONTROL (nestng-crm, the unchanged task).
# Guards before any cell: input digests (INPUTS.sha256), task manifest, Codex binary digest, package PROVENANCE git_commit == CMP_OURS_TAG, SHA256SUMS of the
# package, and after the start the engine environment line and the run configuration (leleka.json) against the references of the owner-default series.
set -uo pipefail
TAG=${CMP_OURS_TAG:-83bdd85bb482}
TARBALL=${CMP_TARBALL:-/data/leleka-e2e/prefill-latency/release-s22/leleka-0.1.0-83bdd85bb482-linux-x86_64.tar.xz}
ORCH=/data/leleka-e2e/prefill-latency/orchestrator-subagents-smoke
RUN=${CMP_RUN:-/data/leleka-e2e/prefill-latency/runs/codex-orchestrator-subagents-smoke-crm-release-$TAG}
CMP=/data/leleka-e2e/codex-compare
CODEX=/home/para/work/codex-e2e/bin/codex
CODEX_SHA=399ff69c431c066e40de318fba45c2b07f45a76b19939d247ee4828fc70c4215
LOCK=/data/leleka-e2e/gpu.lock
G=$HOME/work/gpu-runs
CUBLAS=$HOME/cuda-toolkits/cublas-12.9.1.4/lib
WALL_ORCH=${CMP_WALL_ORCH:-1500}; WALL_CONTROL=${CMP_WALL_CONTROL:-900}; ROUNDS=${CMP_ROUNDS:-400}
NODE_BIN=$(ls -d "$CMP"/toolchain/node-v*-linux-x64/bin 2>/dev/null | tail -1)
NM=$CMP/nm
VAR=LEL
mkdir -p "$RUN" "$RUN/$VAR"
exec > >(tee -a "$RUN/job-$VAR.log") 2>&1
log() { echo "[orch $(date -u +%T)] $*"; }
note() { echo "[$(date -u +%FT%TZ)] [DEV orchestrator-smoke] $*" >>/data/leleka-e2e/decode/notes.md; }
die() { echo "REFUSED: $1"; exit "${2:-3}"; }

# ---- guards (before the GPU lock) -------------------------------------------------------------------------------------------------------------
( cd "$CMP" && sha256sum --quiet -c INSTALL.sha256 ) || die "installed comparison tools differ from INSTALL.sha256"
( cd "$ORCH" && sha256sum --quiet -c INPUTS.sha256 ) || die "orchestrator inputs differ from INPUTS.sha256"
python3 -I "$ORCH/tools/delta/taskfile.py" check "$ORCH/tasks" >"$RUN/tasks-check.txt" 2>&1 || die "task files differ from their manifest"
[ -x "$CODEX" ] && [ "$(sha256sum "$CODEX" | cut -c1-64)" = "$CODEX_SHA" ] || die "codex binary missing or not the pinned 0.163.0 digest"
[ -n "$NODE_BIN" ] && [ -x "$NODE_BIN/node" ] && [ -f "$CMP/toolchain/NESTNG_OK" ] || die "node toolchain or NESTNG_OK missing"
[ -d "$NM/backend/node_modules" ] && [ -d "$NM/frontend/node_modules" ] || die "shared node_modules missing"
FD=${LELEKA_STRA169_KAR_FD:-}
readlink "/proc/self/fd/$FD" 2>/dev/null | grep -q '^/memfd:' || die "needs the holder's sealed memfd"
[ -d "$G/MODEL.lock" ] || die "MODEL.lock is not held"
got=0
for _ in $(seq 1 4320); do
  if mkdir "$LOCK" 2>/dev/null; then echo "codex-orchestrator-smoke $(date -u +%FT%TZ) $RUN" >"$LOCK/owner"; got=1; break; fi
  sleep 5
done
[ $got = 1 ] || die "GPU lock held by: $(cat $LOCK/owner 2>/dev/null)"
SUP_PID=; MON_PID=
stop_stack() {
  if [ -n "$SUP_PID" ] && kill -0 "$SUP_PID" 2>/dev/null; then kill -TERM "$SUP_PID" 2>/dev/null; for _ in $(seq 1 120); do kill -0 "$SUP_PID" 2>/dev/null || break; sleep 2; done; fi
  SUP_PID=
}
cleanup() {
  stop_stack
  [ -n "$MON_PID" ] && kill "$MON_PID" 2>/dev/null
  pkill -KILL -f "$CMP/ours-prefix-$TAG/bin/" 2>/dev/null
  sleep 3
  rm -f "$LOCK/owner"; rmdir "$LOCK" 2>/dev/null
  note "orchestrator smoke block ended: $RUN"
}
trap cleanup EXIT
note "orchestrator smoke started: $RUN release=$TAG wall_orch=$WALL_ORCH control=${CMP_CONTROL:-1}; holds gpu.lock"
if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ]; then die "something uses the GPU"; fi
if pgrep -u "$USER" -x 'leleka-inference|strata-next|leleka-daemon' >/dev/null; then die "a stack process exists"; fi
for p in 18766 18080 8081 8090; do ss -ltn "sport = :$p" 2>/dev/null | grep -q LISTEN && die "port $p in use"; done
export LD_LIBRARY_PATH=$CUBLAS:$HOME/cuda-toolkits/13.2.2/lib64:${LD_LIBRARY_PATH:-}
export PATH=$NODE_BIN:$PATH NG_CLI_ANALYTICS=false npm_config_cache=/tmp/cmp-npm-cache npm_config_update_notifier=false npm_config_fund=false npm_config_audit=false CI=1
{ date -u +%FT%TZ; uname -r; nvidia-smi --query-gpu=name,driver_version,power.limit --format=csv,noheader; free -g | sed -n 2p; uptime; $CODEX --version; node --version; sha256sum "$CODEX"; } | tee "$RUN/$VAR/host.txt"
STK=$RUN/$VAR/stack; mkdir -p "$STK"
nvidia-smi --query-gpu=timestamp,temperature.gpu,clocks.sm,clocks.mem,power.draw,utilization.gpu --format=csv -l 10 >"$STK/mon.csv" 2>/dev/null & MON_PID=$!

# ---- the release package (prepared once into $CMP/ours-*-$TAG by the owner-default series, reused) --------------------------------------------
P=$CMP/ours-pkg-$TAG; AS=$CMP/ours-assets; ST=$CMP/ours-state-$TAG; PFX=$CMP/ours-prefix-$TAG; BIN=$P/bin
PROV=/data/leleka-e2e/prefill-latency/tools/prov_commit.py
[ -x "$P/bin/leleka" ] || { mkdir -p "$P" && tar -xJf "$TARBALL" -C "$P" --strip-components=1 || die "unpack failed" 5; }
python3 -I "$PROV" "$P/PROVENANCE.json" "$TAG" >/dev/null || { head -20 "$P/PROVENANCE.json"; die "package PROVENANCE git_commit does not match $TAG" 5; }
log "package provenance: commit $(python3 -I $PROV $P/PROVENANCE.json), tarball sha256 $(sha256sum $TARBALL | cut -c1-16)"
( cd "$P" && sha256sum --quiet -c SHA256SUMS && echo "SHA256SUMS ok" ) || die "package SHA256SUMS" 5
"$BIN/leleka" version | tee "$STK/version.txt"; sha256sum "$TARBALL" | tee -a "$STK/version.txt"
[ "$(sha256sum "$TARBALL" | cut -c1-64)" = "$(cat $ORCH/reference/tarball.sha256)" ] || die "tarball sha256 differs from the owner-default series" 5
COMMON="--assets $AS --state-dir $ST --prefix $PFX --bin-src $BIN --cublas-dir $CUBLAS --trust-archive --kar-fd $FD"
[ -f "$ST/leleka.json" ] || die "state of $TAG is not prepared (run the owner-default series first)" 6
log "leleka up --foreground (shipped configuration)"
t0=$(date +%s)
setsid "$BIN/leleka" up --foreground $COMMON --timeout-s 1800 >"$STK/up-foreground.txt" 2>&1 &
SUP_PID=$!
ready=0
for _ in $(seq 1 700); do
  if "$PFX/bin/leleka" status --state-dir "$ST" >/dev/null 2>&1; then ready=1; break; fi
  kill -0 "$SUP_PID" 2>/dev/null || break
  sleep 3
done
[ $ready = 1 ] || { log "NOT READY after $(( $(date +%s) - t0 )) s"; tail -20 "$STK/up-foreground.txt" | cut -c1-240; exit 7; }
log "ready after $(( $(date +%s) - t0 )) s"; echo "$(( $(date +%s) - t0 ))" >"$STK/ready_s.txt"
"$PFX/bin/leleka" status --state-dir "$ST" >"$STK/status.txt" 2>&1; "$PFX/bin/leleka" status --state-dir "$ST" --json >"$STK/status.json" 2>&1
"$PFX/bin/leleka" verify --quick --state-dir "$ST" --assets "$AS" >"$STK/verify-quick.txt" 2>&1

# ---- configuration proof: the engine environment line and the run configuration must equal the owner-default series --------------------------------
grep -m1 'engine environment:' "$STK/up-foreground.txt" >"$STK/engine-environment.txt"
if ! cmp -s "$STK/engine-environment.txt" "$ORCH/reference/engine-environment.txt"; then
  log "ENGINE ENVIRONMENT DIFFERS from the owner-default series"; diff "$STK/engine-environment.txt" "$ORCH/reference/engine-environment.txt" | cut -c1-400; exit 8
fi
cp "$ST/leleka.json" "$STK/leleka.json"; cp "$ST/profile.json" "$STK/profile.json" 2>/dev/null
[ "$(sha256sum "$ST/leleka.json" | cut -c1-64)" = "$(cat $ORCH/reference/leleka-json.sha256)" ] || { log "leleka.json DIFFERS from the owner-default series"; exit 8; }
log "configuration proof ok: engine environment line and leleka.json identical to the owner-default series"

run_cell() {  # $1 task  $2 rep  $3 wall s  $4 extra config ('|' separates lines)  $5 cell dir
  local task=$1 rep=$2 wall=$3 extra=$4 cell=$5 link="" t1 rc
  [ -f "$cell/cell.json" ] && { log "cell $cell already done: skipped"; return; }
  case "$task" in nestng-crm*) link="--link-tree backend/node_modules=$NM/backend/node_modules --link-tree frontend/node_modules=$NM/frontend/node_modules";; esac
  echo "$task $(wc -c <"$ST/logs/requests.log") $(wc -c <"$ST/logs/engine.log") $(date -u +%FT%TZ) start" >>"$STK/log-offsets.txt"
  t1=$(date +%s)
  E2E_API_KEY=$KEY CLD_CODEX=$CODEX timeout $((wall + 900)) python3 -I "$ORCH/tools/delta/cell.py" --cell-dir "$cell" --variant "$VAR" --task "$task" --rep "$rep" \
    --tasks-root "$ORCH/tasks" --upstream http://127.0.0.1:8081 --upstream-model qwen-iq3 --codex-bin "$CODEX" --codex-sha256 "$CODEX_SHA" --wall-limit "$wall" --max-rounds "$ROUNDS" \
    --engine-log "$ST/logs/engine.log" --active-dir "$RUN/active-$VAR" --config-extra "$extra" $link >"$cell.out" 2>&1; rc=$?
  echo "$task $(wc -c <"$ST/logs/requests.log") $(wc -c <"$ST/logs/engine.log") $(date -u +%FT%TZ) end" >>"$STK/log-offsets.txt"
  log "cell $task r$rep rc=$rc $(( $(date +%s) - t1 )) s: $(tail -1 "$cell.out" | cut -c1-200)"
}
KEY=$(cat "$ST/api-key")
BASE_EXTRA='model_auto_compact_token_limit = 100000000'
run_cell smoke-mini 101 3000 "$BASE_EXTRA" "$RUN/$VAR/smoke-mini-r101"
run_cell nestng-crm-orch 1 "$WALL_ORCH" "$BASE_EXTRA|features.multi_agent = true|agents.max_threads = 3" "$RUN/$VAR/nestng-crm-orch-r1"
[ "${CMP_CONTROL:-1}" = 1 ] && run_cell nestng-crm 1 "$WALL_CONTROL" "$BASE_EXTRA" "$RUN/$VAR/nestng-crm-r1"
cp "$ST/logs/engine.log" "$STK/engine.log" 2>/dev/null; cp "$ST/logs/requests.log" "$STK/requests.log" 2>/dev/null; cp "$ST/logs/api.log" "$STK/api.log" 2>/dev/null
"$PFX/bin/leleka" verify --quick --state-dir "$ST" --assets "$AS" >"$STK/verify-quick-end.txt" 2>&1
stop_stack
log "done"
