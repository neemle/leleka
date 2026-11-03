#!/usr/bin/env bash
# HOLDER JOB (rnr5090): acceptance of a release package on the real model (docs/release/5090-v0.1-checklist.md section 7). Queue protocol:
#   mkdir -p /data/leleka-e2e/release-5090/jobs && cp accept-5090-job.sh there; stub in ~/work/gpu-runs/holder2/jobs/rel5090-accept.sh:
#       REL_TARBALL=/data/leleka-e2e/release-5090/<name>.tar.xz exec bash /data/leleka-e2e/release-5090/jobs/accept-5090-job.sh
# It inherits the holder's sealed KAR memfd (LELEKA_STRA169_KAR_FD) and holds /data/leleka-e2e/gpu.lock for its whole life. Everything it writes
# is under one new directory $RUN (plus the lock and the job log). No system setting is touched; nothing is installed; page cache is released
# per file with posix_fadvise(DONTNEED), never with drop_caches.
#
# Steps:
#   0 guards       memfd inherited, MODEL.lock held, GPU idle, ports free, no stack process, enough MemAvailable
#   1 unpack       the tarball into $RUN/pkg; SHA256SUMS; `leleka version`; binary digests against MANIFEST.json
#   2 up           `leleka up --dry-run` (the plan), then `leleka up --mode none` from an assets overlay WITHOUT data/expert-profile.bin
#                  (symlinks to the real shards, archive, MTP pack): the embedded expert table must be provisioned and checked
#   3 verify       `leleka verify` (full hash of shards + archive vs the pins, renews the stamps), timed
#   4 cold start   model files evicted per file; `leleka up --foreground --kar-fd` (the end-to-end command), time from launch to /ready;
#                  engine load laps; `leleka status` / `verify --quick` (expert tier ON), /v1/models, /metrics, `leleka logs`, `leleka report`
#   5 codex        the real Codex CLI through the gateway: smoke-mini and fixbug-ledger of the frozen task set (cell.py, logging proxy)
#   6 wrap-up      clean SIGTERM, no leftover process, VRAM back, lock released
# Environment: REL_TARBALL (required), REL_RUN (default /data/leleka-e2e/release-5090/runs/accept-<utc>), REL_CODEX_TASKS ("smoke-mini fixbug-ledger").
set -uo pipefail
TARBALL=${REL_TARBALL:?REL_TARBALL}
R=/data/leleka-e2e/release-5090
RUN=${REL_RUN:-$R/runs/accept-$(date -u +%Y%m%dT%H%M%SZ)}
TASKS_LIST=${REL_CODEX_TASKS:-"smoke-mini fixbug-ledger"}
A=/home/para/work/leleka/models/leleka-gates/assets
CUBLAS=$HOME/cuda-toolkits/cublas-12.9.1.4/lib
LOCK=/data/leleka-e2e/gpu.lock
G=$HOME/work/gpu-runs
FD=${LELEKA_STRA169_KAR_FD:-}
CLD=/data/leleka-e2e/codex-lossy-delta
CODEX=/home/para/work/codex-e2e/bin/codex
mkdir -p "$RUN"
exec > >(tee -a "$RUN/job.log") 2>&1
log() { echo "[rel5090 $(date -u +%T)] $*"; }
note() { echo "[$(date -u +%FT%TZ)] [DEV release-5090] $*" >>/data/leleka-e2e/decode/notes.md; }

# ---- 0. guards ------------------------------------------------------------------------------------------------------------
[ -f "$TARBALL" ] || { echo "no tarball $TARBALL"; exit 3; }
STANDALONE=0
if [ -n "$FD" ] && readlink "/proc/self/fd/$FD" 2>/dev/null | grep -q '^/memfd:'; then
  [ -d "$G/MODEL.lock" ] || { echo "refusing: MODEL.lock is not held"; exit 3; }
elif [ "${REL_STANDALONE:-0}" = 1 ]; then
  # no lab holder: the job takes MODEL.lock itself and `leleka up` seals the archive itself (the product's own path, sparse copy)
  mkdir "$G/MODEL.lock" 2>/dev/null || { echo "refusing: MODEL.lock is held (stop the holder first)"; exit 3; }
  STANDALONE=1; FD=
else
  echo "refusing: no sealed memfd inherited (run as a holder job, or set REL_STANDALONE=1 with the holder stopped)"; exit 3
fi
got=0
for _ in $(seq 1 1080); do
  if mkdir "$LOCK" 2>/dev/null; then echo "release-5090 accept $(date -u +%FT%TZ) $RUN" >"$LOCK/owner"; got=1; break; fi
  sleep 5
done
[ $got = 1 ] || { echo "GPU lock held by: $(cat $LOCK/owner 2>/dev/null)"; exit 3; }
note "accept job started: $RUN, tarball $(basename "$TARBALL"); holds gpu.lock"
SUP_PID=
cleanup() {
  log "cleanup"
  if [ -n "$SUP_PID" ] && kill -0 "$SUP_PID" 2>/dev/null; then kill -TERM "$SUP_PID" 2>/dev/null; for _ in $(seq 1 90); do kill -0 "$SUP_PID" 2>/dev/null || break; sleep 2; done; fi
  pkill -KILL -f "$RUN/prefix/bin/" 2>/dev/null; pkill -KILL -f "$RUN/pkg/" 2>/dev/null
  sleep 3
  log "leftover processes of this run (expect none):"; pgrep -af "$RUN/(prefix|pkg)/" | cut -c1-160 || echo "  none"
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
  rm -f "$LOCK/owner"; rmdir "$LOCK" 2>/dev/null
  [ "$STANDALONE" = 1 ] && rmdir "$G/MODEL.lock" 2>/dev/null
  note "accept job ended: $RUN (job.log, SUMMARY.txt there); gpu.lock released"
}
trap cleanup EXIT
if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ]; then echo "refusing: something uses the GPU"; exit 3; fi
if pgrep -u "$USER" -x 'leleka-inference|strata-next|leleka-daemon' >/dev/null; then echo "refusing: a stack process exists"; exit 3; fi
for p in 18766 18080 8081; do ss -ltn "sport = :$p" 2>/dev/null | grep -q LISTEN && { echo "port $p in use"; exit 3; }; done
for _ in $(seq 1 90); do avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); [ "$avail" -ge 60 ] && break; sleep 10; done
[ "$avail" -ge 60 ] || { echo "refusing: MemAvailable $avail GiB < 60"; exit 4; }
export LD_LIBRARY_PATH=$CUBLAS:$HOME/cuda-toolkits/13.2.2/lib64:${LD_LIBRARY_PATH:-}
{ date -u +%FT%TZ; uname -r; nvidia-smi --query-gpu=name,driver_version,memory.used,power.limit --format=csv,noheader; free -g | head -2; uptime; } | tee "$RUN/host.txt"
evict() { python3 -c 'import os,sys
for p in sys.argv[1:]:
    if not os.path.isfile(p): continue
    fd=os.open(p,os.O_RDONLY); os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED); os.close(fd)' "$@"; }
SUMMARY=$RUN/SUMMARY.txt
sum() { echo "$*" | tee -a "$SUMMARY"; }

# ---- 1. unpack -------------------------------------------------------------------------------------------------------------
log "1. unpack"
mkdir -p "$RUN/pkg" && tar -xJf "$TARBALL" -C "$RUN/pkg" --strip-components=1 || { echo "unpack failed"; exit 5; }
P=$RUN/pkg; BIN=$P/bin
( cd "$P" && sha256sum --quiet -c SHA256SUMS && echo "SHA256SUMS ok" ) | tee -a "$SUMMARY"
"$BIN/leleka" version | tee -a "$SUMMARY"
sum "tarball sha256 $(sha256sum "$TARBALL" | cut -c1-64)"
for b in leleka strata-next leleka-inference leleka-daemon leleka-cli leleka-seal-exec; do
  m=$(sed -n "s/.*\"$b\": *\"\\([0-9a-f]*\\)\".*/\\1/p" "$P/MANIFEST.json" | head -1); h=$(sha256sum "$BIN/$b" | cut -c1-64)
  [ "$m" = "$h" ] && echo "digest ok $b" || { sum "DIGEST MISMATCH $b"; exit 5; }
done

# ---- 2. up (dry run, then prepare from an assets overlay without the expert table) ------------------------------------------
log "2. leleka up"
AS=$RUN/assets; mkdir -p "$AS/data"
ln -s "$A/model" "$AS/model"; ln -s "$A/tokenizer-assets" "$AS/tokenizer-assets"
ln -s "$A/qwen-iq3-s-l2-v4.kar" "$AS/qwen-iq3-s-l2-v4.kar"; cp "$A/qwen-iq3-s-l2-v4.kar.provenance.json" "$AS/qwen-iq3-s-l2-v4.kar.provenance.json"   # a real file: the engine refuses a symlinked provenance
# the engine refuses a symlinked MTP/iq3 directory or file: hard links (same filesystem, no bytes written) give real directories and regular files
cp -al "$A/data/iq3_s" "$AS/data/iq3_s"; cp -al "$A/data/mtp-rt" "$AS/data/mtp-rt"
[ ! -e "$AS/data/expert-profile.bin" ] && sum "overlay assets: data/expert-profile.bin absent (the embedded table must be provisioned)"
ST=$RUN/state; PFX=$RUN/prefix
COMMON="--assets $AS --state-dir $ST --prefix $PFX --bin-src $BIN --cublas-dir $CUBLAS --trust-archive"
[ -n "$FD" ] && COMMON="$COMMON --kar-fd $FD"
"$BIN/leleka" up --dry-run --mode none $COMMON >"$RUN/up-dry-run.txt" 2>&1; echo "dry-run rc=$?" | tee -a "$SUMMARY"
grep -iE "FAIL|WARN|profile|expert|memfd|mode" "$RUN/up-dry-run.txt" | cut -c1-240 | head -30
t0=$(date +%s)
timeout 3000 "$BIN/leleka" up --mode none $COMMON >"$RUN/up-prepare.txt" 2>&1; rc=$?
sum "up --mode none rc=$rc seconds=$(( $(date +%s) - t0 ))"; grep -v '^\s*$' "$RUN/up-prepare.txt" | cut -c1-240 | tail -30
[ -f "$ST/leleka.json" ] || { sum "up did not prepare the state"; exit 6; }
EP=$AS/data/expert-profile.bin
if [ -f "$EP" ]; then sum "expert table provisioned by up: $(sha256sum "$EP" | cut -c1-64) ($(stat -c %s "$EP") bytes; pinned 8f59b4aa...388975baf)"; else sum "EXPERT TABLE NOT PROVISIONED"; exit 6; fi
python3 - "$ST/leleka.json" <<'PY' | tee -a "$SUMMARY"
import json, sys
p = json.load(open(sys.argv[1]))["profile"]
print("planned profile", p["name"], "kar_source", p["kar_source"], "memfd_extents", p.get("memfd_extents"), "expert_source", p["expert_source"], "prefix_cache", p["memory"]["prefix_cache_mib"])
sys.exit(0 if (p["kar_source"], p["expert_source"]) == ("memfd", "resident") else 1)
PY
[ "${PIPESTATUS[0]}" = 0 ] || { sum "the planner did not choose the production form"; exit 6; }

# ---- 3. full verify ----------------------------------------------------------------------------------------------------------
log "3. leleka verify (full hash)"
t0=$(date +%s)
timeout 3000 "$BIN/leleka" verify --assets "$AS" --state-dir "$ST" --prefix "$PFX" >"$RUN/verify-full.txt" 2>&1; rc=$?
sum "leleka verify (full) rc=$rc seconds=$(( $(date +%s) - t0 ))"; tail -12 "$RUN/verify-full.txt" | cut -c1-240

# ---- 4. cold start through `leleka up --foreground` --------------------------------------------------------------------------
log "4. cold start (files evicted per file, no drop_caches)"
evict "$A"/model/*.gguf "$A/qwen-iq3-s-l2-v4.kar" "$A"/data/mtp-rt/* "$A"/data/iq3_s/* 2>/dev/null
cached=$(awk '/^Cached/{print int($2/1048576)}' /proc/meminfo); sum "page cache (Cached) before the start: ${cached} GiB; MemAvailable $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) GiB"
if [ -n "$FD" ]; then
  # the lab holder owns a sealed copy already; time the product's own seal (cold files, sparse copy of the serve path's extents) separately
  evict "$A/qwen-iq3-s-l2-v4.kar"
  t1=$(date +%s.%N)
  LELEKA_LOAD_THREADS=8 "$BIN/leleka" seal-exec --file "$A/qwen-iq3-s-l2-v4.kar" --expect-bytes 55295529472 --sparse-ple -- /bin/true >"$RUN/seal-product.txt" 2>&1
  sum "product seal (leleka seal-exec --sparse-ple, KAR evicted first) rc=$? $(awk -v a=$t1 -v b=$(date +%s.%N) 'BEGIN{printf "%.1f s", b-a}'): $(tail -1 "$RUN/seal-product.txt" | cut -c1-160)"
  evict "$A"/model/*.gguf "$A/qwen-iq3-s-l2-v4.kar" "$A"/data/mtp-rt/* "$A"/data/iq3_s/* 2>/dev/null
fi
t0=$(date +%s)
setsid "$BIN/leleka" up --foreground $COMMON --timeout-s 1800 >"$RUN/up-foreground.txt" 2>&1 &
SUP_PID=$!
ready=0
for _ in $(seq 1 700); do
  if "$PFX/bin/leleka" status --state-dir "$ST" >/dev/null 2>&1; then ready=1; break; fi
  kill -0 "$SUP_PID" 2>/dev/null || break
  sleep 3
done
T_READY=$(( $(date +%s) - t0 ))
if [ $ready != 1 ]; then sum "NOT READY after ${T_READY} s"; tail -30 "$RUN/up-foreground.txt" | cut -c1-240; tail -30 "$ST/logs/engine.log" 2>/dev/null | cut -c1-240; exit 7; fi
if [ -n "$FD" ]; then sum "cold start: launch of 'leleka up --foreground --kar-fd' to /ready: ${T_READY} s (the holder's own seal is not included; see the product seal line above)"; else sum "cold start: launch of 'leleka up --foreground' (it seals the archive itself) to /ready: ${T_READY} s"; fi
grep -a "leleka-load-time" "$ST/logs/engine.log" "$RUN/up-foreground.txt" 2>/dev/null | cut -c1-200 | tee "$RUN/load-laps.txt" | tail -14
sum "after ready: MemAvailable $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) GiB, Shmem $(awk '/^Shmem:/{print int($2/1048576)}' /proc/meminfo) GiB, Cached $(awk '/^Cached/{print int($2/1048576)}' /proc/meminfo) GiB; VRAM $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
"$PFX/bin/leleka" status --state-dir "$ST" 2>&1 | tee "$RUN/status.txt" | cut -c1-200 | head -40
"$PFX/bin/leleka" status --state-dir "$ST" --json >"$RUN/status.json" 2>&1
"$PFX/bin/leleka" verify --quick --state-dir "$ST" --assets "$AS" >"$RUN/verify-quick.txt" 2>&1; sum "verify --quick rc=$?"; head -30 "$RUN/verify-quick.txt" | cut -c1-200
grep -iE "expert tier|expert_tier|expert-profile" "$RUN/status.txt" "$RUN/verify-quick.txt" | cut -c1-200 | tee -a "$SUMMARY"
KEY=$(cat "$ST/api-key")
curl -s -H "Authorization: Bearer $KEY" http://127.0.0.1:8081/v1/models | cut -c1-200 | tee "$RUN/models.json"; echo
curl -s -o /dev/null -w "unauthenticated /v1/models -> %{http_code}\n" http://127.0.0.1:8081/v1/models | tee -a "$SUMMARY"
curl -s -H "Authorization: Bearer $KEY" "http://127.0.0.1:8081/metrics?format=prometheus" | head -20 >"$RUN/metrics-head.txt"; wc -l "$RUN/metrics-head.txt"
"$PFX/bin/leleka" logs --state-dir "$ST" --tail 10 2>&1 | cut -c1-200 | head -12
"$PFX/bin/leleka" report --state-dir "$ST" 2>&1 | head -12 | cut -c1-200

# ---- 5. Codex through the gateway ---------------------------------------------------------------------------------------------
log "5. real Codex CLI"
export E2E_API_KEY=$KEY CLD_CODEX=$CODEX
[ -x "$CODEX" ] && sum "codex: $($CODEX --version)"
for T in $TASKS_LIST; do
  CELL=$RUN/codex/$T
  t1=$(date +%s)
  timeout 2700 python3 -I "$CLD/delta/cell.py" --cell-dir "$CELL" --variant REL --task "$T" --rep 1 --tasks-root "$CLD/tasks" \
      --upstream http://127.0.0.1:8081 --upstream-model qwen-iq3 --codex-bin "$CODEX" --wall-limit 1500 --max-rounds 120 \
      --engine-log "$ST/logs/engine.log" --active-dir "$RUN/codex-active" >"$RUN/codex-$T.out" 2>&1; rc=$?
  sum "codex task $T: cell.py rc=$rc, $(( $(date +%s) - t1 )) s"
  python3 - "$CELL/cell.json" <<'PY' | tee -a "$SUMMARY"
import json, sys
try:
    c = json.load(open(sys.argv[1]))
except Exception as e:
    print("  no cell.json:", e); sys.exit(0)
keep = {k: c[k] for k in c if k in ("termination", "accepted", "acceptance_rc", "rounds", "rounds_ok", "rounds_failed", "wall_s", "codex_rc", "ctx_peak", "decode_tok_s", "error")}
print("  ", json.dumps(keep) if keep else json.dumps(c)[:600])
PY
  tail -3 "$CELL/acceptance.log" 2>/dev/null | cut -c1-200
done
"$PFX/bin/leleka" status --state-dir "$ST" 2>&1 | cut -c1-200 | head -30
"$PFX/bin/leleka" verify --quick --state-dir "$ST" --assets "$AS" >"$RUN/verify-quick-end.txt" 2>&1; sum "verify --quick at the end rc=$?"
grep -c . "$ST/logs/requests.log" 2>/dev/null | sed 's/^/requests.log lines: /' | tee -a "$SUMMARY"
grep -aci "generation failed\|panic\|ERROR" "$ST/logs/engine.log" "$ST/logs/api.log" 2>/dev/null | tee -a "$SUMMARY"

# ---- 6. wrap-up --------------------------------------------------------------------------------------------------------------
log "6. wrap-up"
kill -TERM "$SUP_PID" 2>/dev/null
for _ in $(seq 1 120); do kill -0 "$SUP_PID" 2>/dev/null || break; sleep 2; done
kill -0 "$SUP_PID" 2>/dev/null && sum "supervisor still running after 240 s" || sum "supervisor exited after SIGTERM"
SUP_PID=
sleep 3
sum "leftover stack processes: $(pgrep -af "$RUN/(prefix|pkg)/" | wc -l); VRAM now $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
log "done; SUMMARY.txt:"; cat "$SUMMARY"
