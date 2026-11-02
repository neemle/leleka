#!/usr/bin/env bash
# HOLDER JOB (rnr5090): the unattended-service soak on the real model. Run it only through the queue:
#   cp scripts/soak/soak-job.sh ~/work/gpu-runs/holder2/jobs/unattended-soak.sh      (the holder runs one job at a time)
# It inherits the holder's sealed KAR memfd (LELEKA_STRA169_KAR_FD) and takes /data/leleka-e2e/gpu.lock for its whole life.
#
# What it does, in order (everything under one new directory $RUN; nothing outside it is written except the lock and the job log):
#   0 guards            memfd inherited, MODEL.lock held, GPU idle, ports free, no stack process, >= 60 GiB available
#   1 seal-probe        the product's archive copy (O_DIRECT, 32 x 8 MiB) on two real files, memfd vs file SHA-256
#   2 prepare           `leleka up --mode none` from nothing: state, tokens, API key, configs, verification
#   3 cold load A/B     shards evicted from the page cache (posix_fadvise DONTNEED); start with the default read path, record the
#                       load laps, SIGTERM; evict again; start with LELEKA_LOAD_READ=legacy (the second start has the warmer drive,
#                       which favours the old path), record the laps, SIGTERM. The soak then starts the default path again.
#   4 soak              scripts/soak/soak.py for SOAK_DURATION_S with faults (see its --faults); a restart loop plays systemd
#                       (Restart=on-failure + the cgroup kill of the children) so that "kill the supervisor" is a real fault
#   5 wrap-up           leleka status / verify --quick, clean SIGTERM, no leftover process, VRAM back, lock released
#
# Environment (all optional but SOAK_BIN):
#   SOAK_BIN        directory with leleka leleka-inference leleka-daemon leleka-cli leleka-seal-exec strata-next   (required)
#   SOAK_DURATION_S soak length                          (default 5400)
#   SOAK_FAULTS     --faults of soak.py                  (default: engine, hang, api, gateway, abort, logs, burst, supervisor)
#   SOAK_STALL_S    API stall timeout of this run        (default 300; the product default is 600: compressed so that a hang costs minutes)
#   SOAK_RUN        run directory                        (default /data/leleka-e2e/unattended/soak-<utc>)
#   SOAK_SKIP_AB=1  skip step 3 (start once, default read path)
set -uo pipefail
U=/data/leleka-e2e/unattended
RUN=${SOAK_RUN:-$U/soak-$(date -u +%Y%m%dT%H%M%SZ)}
BIN=${SOAK_BIN:?SOAK_BIN}
DUR=${SOAK_DURATION_S:-5400}
STALL=${SOAK_STALL_S:-300}
A=/home/para/work/leleka/models/leleka-gates/assets
CUBLAS=$HOME/cuda-toolkits/cublas-12.9.1.4/lib
LOCK=/data/leleka-e2e/gpu.lock
G=$HOME/work/gpu-runs
FD=${LELEKA_STRA169_KAR_FD:-}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SOAK_PY=${SOAK_PY:-$U/soak/soak.py}
mkdir -p "$RUN"
exec > >(tee -a "$RUN/job.log") 2>&1
log() { echo "[soak-job $(date -u +%T)] $*"; }

# ---- 0. guards ------------------------------------------------------------------------------------------------------------
if [ -z "$FD" ] || ! readlink "/proc/self/fd/$FD" 2>/dev/null | grep -q '^/memfd:'; then echo "refusing: no sealed memfd inherited (run as a holder job)"; exit 3; fi
[ -d "$G/MODEL.lock" ] || { echo "refusing: MODEL.lock is not held"; exit 3; }
for b in leleka leleka-inference leleka-daemon leleka-cli leleka-seal-exec strata-next; do [ -x "$BIN/$b" ] || { echo "missing $BIN/$b"; exit 3; }; done
[ -f "$SOAK_PY" ] || { echo "missing $SOAK_PY"; exit 3; }
got=0
for i in $(seq 1 1080); do
  if mkdir "$LOCK" 2>/dev/null; then echo "unattended-soak $(date -u +%FT%TZ) $RUN" >"$LOCK/owner"; got=1; break; fi
  sleep 5
done
[ $got = 1 ] || { echo "GPU lock held by: $(cat $LOCK/owner 2>/dev/null)"; exit 3; }
SUP_LOOP_PID=
cleanup() {
  log "cleanup"
  touch "$RUN/STOP-SUP"
  if [ -n "$SUP_LOOP_PID" ]; then
    pkill -TERM -f "$RUN/prefix/bin/leleka run" 2>/dev/null
    for _ in $(seq 1 90); do kill -0 "$SUP_LOOP_PID" 2>/dev/null || break; sleep 2; done
    kill "$SUP_LOOP_PID" 2>/dev/null
  fi
  pkill -KILL -f "$RUN/prefix/bin/" 2>/dev/null
  sleep 3
  log "leftover processes of this run (expect none):"; pgrep -af "$RUN/prefix/bin" | cut -c1-160 || echo "  none"
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
  rm -f "$LOCK/owner"; rmdir "$LOCK" 2>/dev/null
}
trap cleanup EXIT
if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ]; then echo "refusing: something uses the GPU"; nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv,noheader; exit 3; fi
if pgrep -u "$USER" -x 'leleka-inference|strata-next|leleka-daemon' >/dev/null; then echo "refusing: a stack process exists"; exit 3; fi
for p in 18766 18080 8081; do ss -ltn "sport = :$p" 2>/dev/null | grep -q LISTEN && { echo "port $p in use"; exit 3; }; done
# The pinned (production) form needs 105.5 GiB + 4 GiB free with the archive counted: with the holder's memfd already resident that is
# MemAvailable >= 58 GiB. The previous job's page cache is reclaimable and counts as available; give the kernel a moment.
for _ in $(seq 1 90); do
  avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
  [ "$avail" -ge 60 ] && break
  sleep 10
done
[ "$avail" -ge 60 ] || { echo "refusing: MemAvailable $avail GiB < 60 after 15 min"; exit 4; }
export LD_LIBRARY_PATH=$CUBLAS:$HOME/cuda-toolkits/13.2.2/lib64:${LD_LIBRARY_PATH:-}
log "run dir $RUN; binaries $BIN"; sha256sum "$BIN"/leleka "$BIN"/leleka-inference "$BIN"/strata-next | cut -c1-80
date -u +%FT%TZ; uname -r; nvidia-smi --query-gpu=name,driver_version,memory.used --format=csv,noheader; free -g | head -2
evict() { python3 -c 'import os,sys
for p in sys.argv[1:]:
    fd=os.open(p,os.O_RDONLY); os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED); os.close(fd)' "$@"; }

# ---- 1. seal-probe on real files --------------------------------------------------------------------------------------------
log "1. seal-probe (the archive copy of the service, on real files)"
for f in "$A/data/iq3_s/dense.bin" "$A/data/mtp-rt/experts.bin"; do
  evict "$f"
  "$BIN/leleka" seal-probe "$f" 2>/dev/null | cut -c1-400
done

# ---- 2. prepare ------------------------------------------------------------------------------------------------------------
log "2. leleka up --mode none (prepare from nothing)"
COMMON="--assets $A --state-dir $RUN/state --prefix $RUN/prefix --bin-src $BIN --cublas-dir $CUBLAS --kar-fd $FD --mode none --trust-archive"
t0=$(date +%s)
timeout 3000 "$BIN/leleka" up $COMMON 2>&1 | grep -v '^\s*$' | cut -c1-260 | tail -40
echo "up rc=${PIPESTATUS[0]} seconds=$(( $(date +%s) - t0 ))"
[ -f "$RUN/state/leleka.json" ] || { echo "up did not prepare the state"; exit 5; }
python3 - "$RUN/state/leleka.json" <<'PY' || { echo "the planner did not choose the production form (sealed archive + resident experts): not a representative soak"; exit 6; }
import json, sys
p = json.load(open(sys.argv[1]))["profile"]
print("profile", p["name"], "kar_source", p["kar_source"], "expert_source", p["expert_source"])
sys.exit(0 if (p["kar_source"], p["expert_source"]) == ("memfd", "resident") else 1)
PY
python3 - "$RUN/state/leleka.json" "$STALL" <<'PY'
import json, sys
p, stall = sys.argv[1], int(sys.argv[2])
c = json.load(open(p))
c["request_limits"]["stall_timeout_s"] = stall   # compressed for the soak; the product default is 600
json.dump(c, open(p, "w"), indent=2)
print("request_limits", c["request_limits"], "health", c["health"], "restart", c["restart"], "logs", c["logs"])
PY
"$BIN/leleka" up --dry-run $COMMON 2>&1 | grep -E 'engine environment|mode:' | cut -c1-400
python3 - "$RUN/state/strata.json" "$STALL" <<'PY'
import json, sys
p, stall = sys.argv[1], int(sys.argv[2])
c = json.load(open(p)); c["runtime"]["stall_timeout_s"] = stall; json.dump(c, open(p, "w"), indent=2)
PY
ST=$RUN/state
SUP="$RUN/prefix/bin/leleka run --config $ST/leleka.json --kar-fd $FD"
wait_ready() { # seconds
  for _ in $(seq 1 $(( $1 / 3 ))); do
    "$RUN/prefix/bin/leleka" status --state-dir "$ST" >/dev/null 2>&1 && return 0
    sleep 3
  done
  return 1
}

# ---- 3. cold load A/B -------------------------------------------------------------------------------------------------------
laps() { grep -a -E 'leleka-load-time|expert_bank|page cache of the model shards' "$ST/logs/engine.log" | cut -c1-200 | tail -30; grep -a -E 'model loaded in|sealed|ready:' "$ST/logs/leleka.log" | tail -4; }
start_once() { # label envassign
  evict "$A/model/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf" "$A/model/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf"
  for f in engine.log leleka.log; do [ -f "$ST/logs/$f" ] && mv "$ST/logs/$f" "$ST/logs/$f.before-$1"; done   # this run's own logs, kept
  log "start $1: Cached $(awk '/^Cached/{print int($2/1048576)}' /proc/meminfo) GiB"
  local t=$(date +%s)
  env $2 $SUP >"$RUN/supervisor-$1.out" 2>&1 &
  local pid=$!
  if wait_ready 1800; then log "start $1 ready in $(( $(date +%s) - t )) s"; else log "start $1 NOT ready in 1800 s"; fi
  laps
  echo "$pid" >"$RUN/sup-$1.pid"
}
if [ "${SOAK_SKIP_AB:-0}" != 1 ]; then
  log "3. cold load A/B (shards evicted before each start)"
  start_once default "LELEKA_LOAD_READ=direct"
  kill -TERM "$(cat "$RUN/sup-default.pid")"; for _ in $(seq 1 90); do kill -0 "$(cat "$RUN/sup-default.pid")" 2>/dev/null || break; sleep 2; done
  log "supervisor exit after SIGTERM: leftover $(pgrep -af "$RUN/prefix/bin" | wc -l) process(es)"
  sleep 10
  start_once legacy "LELEKA_LOAD_READ=legacy"
  kill -TERM "$(cat "$RUN/sup-legacy.pid")"; for _ in $(seq 1 90); do kill -0 "$(cat "$RUN/sup-legacy.pid")" 2>/dev/null || break; sleep 2; done
  sleep 10
fi

# ---- 4. soak under a restart loop that plays systemd ----------------------------------------------------------------------
log "4. soak $DUR s under a restart loop (default read path)"
evict "$A/model/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf" "$A/model/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf"
(
  while [ ! -e "$RUN/STOP-SUP" ]; do
    $SUP >>"$RUN/supervisor-loop.out" 2>&1
    rc=$?
    echo "$(date -u +%FT%TZ) supervisor exited rc=$rc" >>"$RUN/supervisor-exits.log"
    [ -e "$RUN/STOP-SUP" ] && break
    # systemd's KillMode: whatever the dead supervisor left behind goes with it
    pkill -KILL -f "$RUN/prefix/bin/leleka-(inference|daemon)" 2>/dev/null; pkill -KILL -f "$RUN/prefix/bin/strata-next" 2>/dev/null
    for _ in $(seq 1 60); do pgrep -f "$RUN/prefix/bin/leleka-inference" >/dev/null || break; sleep 1; done
    sleep 30   # RestartSec=30
  done
) &
SUP_LOOP_PID=$!
FAULTS=${SOAK_FAULTS:-"engine@900,hang@1800,api@2700,gateway@3000,abort@3300,logs@3500,burst@3800,supervisor@4200"}
python3 "$SOAK_PY" --state-dir "$ST" --out "$RUN/soak" --duration-s "$DUR" --faults "$FAULTS" --hang-error-s $(( STALL + 150 )) --hang-recover-s $(( STALL + 900 ))
SOAK_RC=$?
log "soak exit code $SOAK_RC"

# ---- 5. wrap-up --------------------------------------------------------------------------------------------------------------
log "5. status and quick verify while the service runs"
"$RUN/prefix/bin/leleka" status --state-dir "$ST" | cut -c1-200
"$RUN/prefix/bin/leleka" verify --quick --state-dir "$ST" --assets "$A" --prefix "$RUN/prefix" | cut -c1-200
cat "$RUN/supervisor-exits.log" 2>/dev/null
ls -la "$ST/logs"
log "secrets in the logs (file names only):"
grep -l -a -F -f <(cat "$ST/api-key"; sed -n 's/^[A-Z_]*=//p' "$ST/runtime.env") "$ST"/logs/* 2>/dev/null || echo "  none"
exit $SOAK_RC
