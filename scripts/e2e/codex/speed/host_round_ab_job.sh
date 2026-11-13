#!/usr/bin/env bash
# Host-round A/B driver (plan stage 6c, docs/experiments/host-round.md): the decode round's host work between verify graphs.
# Derived from prefill/group-ab/pf_ab_job_q.sh (own package, state and prefix directories under the task root, release identity by PROVENANCE
# git_commit + SHA256SUMS), with CUPTI windows over chosen requests and the arms of this stage. The SAME recorded Codex prompts are replayed
# (67k cell nestng-crm-r2, 30 requests); a variant is NAME or NAME.BLOCK, BLOCK only names the output directory.
# HOLDER JOB (inherits the sealed KAR memfd). Test tooling, never in serving.
#   PF_VARIANTS  space separated variant names     PF_OUT  result directory     PF_MAX  requests per cell     PF_CELLS  recorded cells
#   PF_PKG       the unpacked release package (bin/, PROVENANCE.json, SHA256SUMS)     PF_RELEASE_TAG  its 12-hex commit (checked against PROVENANCE)
#   PF_STATE, PF_PREFIX  state and prefix directories of this package (prepared once with `leleka up --mode none`)
#   HR_TRIG_LINES  CUPTI windows: fire one 15 s window after each of these request counts (default "10 19 28")
# Variants (engine environment of the `leleka up` process; the release profile is the owner default quota=no + PCIe 0.65):
#   D   shipped default                     DT  A/A twin of D
#   DP  D + the step profile (LELEKA_SERVE_PROFILE=1: `DBG profile request` lines with the host spans of every round)
#   DC  D + CUPTI windows (profiling run, never an A/B arm)      DCT  A/A twin of DC
#   W   D + LELEKA_PLE_ON_CHAIN=on (PLE rows of the next window gathered behind the draft steps)    WP  W + profile    WV  W in verify mode (rows compared bit for bit)
#   WC  W + CUPTI windows
#   S   D + LELEKA_SERVE_SWAP_WAIT=off (placement class: swaps polled, not waited for)    SP  S + profile
#   T   D + LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=2 and _ADAPT_SWAPS=48: the same swap throughput per round in bursts that fit under the draft (placement class)    TP  T + profile
#   TW  D + LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=2 (swaps stay 96 per adaptation: twice the swap throughput; the "PW" arm of the 2026-11-12 slots/adapt A/B)    TWP  TW + profile
#   C   the cumulative candidate: W + T (PLE rows on the chain, adapt every 2 rounds with up to 48 swaps)    CP  C + profile
#   T1  D + _ADAPT_EVERY=1 + _ADAPT_SWAPS=48: a burst of 48 swaps after every round (twice the throughput of T, the same burst size)    T1P  T1 + profile
#   DTR D + LELEKA_TRACE_DRAFT=1 (draft ids and probability bits)   WTR  W + the same trace (identity pair)
set -uo pipefail
PL=${PF_ROOT:-/data/leleka-e2e/prefill-latency}
CMP=/data/leleka-e2e/codex-compare
RUN=${PF_OUT:-$PL/runs/main}
VARS=${PF_VARIANTS:-"A L"}
MAXR=${PF_MAX:-0}
CELLS=${PF_CELLS:-"$CMP/runs/main/VANL/nestng-crm-r2"}
LOCK=/data/leleka-e2e/gpu.lock
G=$HOME/work/gpu-runs
CUBLAS=$HOME/cuda-toolkits/cublas-12.9.1.4/lib
FD=${LELEKA_STRA169_KAR_FD:-}
mkdir -p "$RUN"
exec > >(tee -a "$RUN/job-$(date -u +%H%M%S).log") 2>&1
log() { echo "[hr $(date -u +%T)] $*"; }
DRT=/data/leleka-e2e/draft-round; WIN_S=${HR_WIN_S:-15}
# fire one CUPTI window per request count of the list $4 as soon as the replay output file has that many lines (the next request starts at once)
# and the previous window is finished; the window is named after the request it covers (as the speed program's runner does)
cupti_watch() { for want in $4; do
  for _ in $(seq 1 30000); do n=$(wc -l <"$1" 2>/dev/null || echo 0); [ "${n:-0}" -ge "$want" ] && [ ! -e "$2" ] && break; sleep 0.2; done
  printf '{"seconds": %s, "out": "%s/win-r%s", "label": "r%s"}\n' "$WIN_S" "$3" "$((n+1))" "$((n+1))" >"$2.tmp" && mv "$2.tmp" "$2"
  for _ in $(seq 1 600); do [ -e "$3/win-r$((n+1)).done" ] && break; sleep 0.5; done
done; }

note() { log "$*"; }
readlink "/proc/self/fd/$FD" 2>/dev/null | grep -q '^/memfd:' || { echo "needs the holder's sealed memfd"; exit 3; }
# Guard: the shipped profiles read only the PLE extents (~15 GiB, memfd_extents ple_only). A holder that sealed the whole archive (every holder window ends with the FULL
# single-copy-holder.sh) makes `leleka up` refuse ("a second copy of model bytes") and inflates host memory. Allocated size of the inherited memfd, in GiB:
ALLOC_GIB=$(( $(stat -L -c %b "/proc/self/fd/$FD") / 2097152 ))
log "inherited memfd: $ALLOC_GIB GiB allocated"
if [ "${PF_ALLOW_FULL_MEMFD:-0}" != 1 ] && [ "$ALLOC_GIB" -gt "${PF_MEMFD_MAX_GIB:-20}" ]; then
  # newest .running: stale ones of killed jobs exist
  JOBF=$(ls -t "$G"/holder2/jobs/*.running 2>/dev/null | head -1); JOBN=$(basename "${JOBF%.running}")
  [ -n "$JOBN" ] || { echo "memfd is not sparse and the queue entry of this job is unknown"; exit 3; }
  log "memfd is not sparse ($ALLOC_GIB GiB > ${PF_MEMFD_MAX_GIB:-20}): restarting the lab holder sparse and queueing $JOBN again"
  touch "$G/holder2/jobs/STOP"
  ( eval "exec ${FD}>&-"; setsid nohup bash "$PL/tools/pf_sparse_requeue.sh" "$JOBN" > "$PL/window-requeue-$JOBN.launch" 2>&1 < /dev/null & )
  exit 0
fi
[ -d "$G/MODEL.lock" ] || { echo "MODEL.lock is not held"; exit 3; }
PKG=${PF_PKG:-$PL/pkg}
AS=$CMP/ours-assets; ST=${PF_STATE:-$PL/state}; PFX=${PF_PREFIX:-$PL/prefix}; BIN=$PKG/bin
# release layout (PF_RELEASE_TAG=<12 hex>): the package is the unpacked release tarball, identity by PROVENANCE git_commit, state and prefix prepared here once
if [ -n "${PF_RELEASE_TAG:-}" ]; then
  python3 -I "$PL/tools/prov_commit.py" "$PKG/PROVENANCE.json" "$PF_RELEASE_TAG" >/dev/null || { echo "package PROVENANCE git_commit does not match $PF_RELEASE_TAG"; exit 5; }
  (cd "$PKG" && sha256sum -c SHA256SUMS >/dev/null 2>&1) || { echo "the release files do not match $PKG/SHA256SUMS"; exit 5; }
  log "release package: commit $(python3 -I "$PL/tools/prov_commit.py" "$PKG/PROVENANCE.json" "$PF_RELEASE_TAG"), files verified against SHA256SUMS"
  [ -n "${PF_TARBALL:-}" ] && log "release tarball $PF_TARBALL sha256 $(sha256sum "$PF_TARBALL" | cut -c1-64)"
  "$BIN/leleka" profiles show rtx5090-32g >"$RUN/release-profile.json" 2>/dev/null
  if [ ! -f "$ST/leleka.json" ]; then mkdir -p "$ST" "$PFX"; timeout 3000 "$BIN/leleka" up --mode none --assets $AS --state-dir $ST --prefix $PFX --bin-src $BIN --cublas-dir $CUBLAS --trust-archive --kar-fd $FD >"$RUN/up-prepare.txt" 2>&1; log "up --mode none rc=$?"; fi
fi
[ -x "$BIN/leleka" ] && [ -f "$ST/leleka.json" ] || { echo "the prefill-latency package or state is not prepared"; exit 3; }
[ -n "${PF_RELEASE_TAG:-}" ] || (cd "$BIN" && sha256sum -c ../SHA256SUMS >/dev/null 2>&1) || { echo "the package binaries do not match $PKG/SHA256SUMS"; exit 3; }
got=0; for _ in $(seq 1 4320); do if mkdir "$LOCK" 2>/dev/null; then echo "prefill-latency $(date -u +%FT%TZ) $RUN" >"$LOCK/owner"; got=1; break; fi; sleep 5; done
[ $got = 1 ] || { echo "GPU lock held by: $(cat $LOCK/owner 2>/dev/null)"; exit 3; }
SUP_PID=; MON_PID=
stop_stack() { if [ -n "$SUP_PID" ] && kill -0 "$SUP_PID" 2>/dev/null; then kill -TERM "$SUP_PID" 2>/dev/null; for _ in $(seq 1 120); do kill -0 "$SUP_PID" 2>/dev/null || break; sleep 2; done; fi; SUP_PID=; }
cleanup() { stop_stack; [ -n "$MON_PID" ] && kill "$MON_PID" 2>/dev/null; pkill -KILL -f "$PFX/bin/" 2>/dev/null; sleep 3; rm -f "$LOCK/owner"; rmdir "$LOCK" 2>/dev/null; note "prefill-latency job ended: $RUN"; }
trap cleanup EXIT
note "prefill-latency job started: variants [$VARS] cells [$CELLS] out $RUN"
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ] || { echo "something uses the GPU"; exit 3; }
export LD_LIBRARY_PATH=$CUBLAS:$HOME/cuda-toolkits/13.2.2/lib64:${LD_LIBRARY_PATH:-}
COMMON="--assets $AS --state-dir $ST --prefix $PFX --bin-src $BIN --cublas-dir $CUBLAS --trust-archive --kar-fd $FD"
for v in $VARS; do
  D=$RUN/$v; mkdir -p "$D"; vb=${v%%.*}
  [ -f "$D/replay.jsonl" ] && { log "variant $v already done: skipped"; continue; }
  unset LELEKA_SERVE_PROFILE STRATA_VERIFY_PROFILE LELEKA_TRACE_DRAFT LELEKA_PLE_ON_CHAIN LELEKA_SERVE_SWAP_WAIT LELEKA_ORIGINAL_SERVE_ADAPT_EVERY LELEKA_ORIGINAL_SERVE_ADAPT_SWAPS CUDA_INJECTION64_PATH LELEKA_CUPTI_TRIGGER LCT_MAX_SECONDS
  CUPTI=0
  case $vb in
    D|DT) ;;
    DP) export LELEKA_SERVE_PROFILE=1;;
    DC|DCT) CUPTI=1;;
    W) export LELEKA_PLE_ON_CHAIN=on;;
    WP) export LELEKA_PLE_ON_CHAIN=on LELEKA_SERVE_PROFILE=1;;
    WV) export LELEKA_PLE_ON_CHAIN=verify;;
    WC) export LELEKA_PLE_ON_CHAIN=on; CUPTI=1;;
    S) export LELEKA_SERVE_SWAP_WAIT=off;;
    SP) export LELEKA_SERVE_SWAP_WAIT=off LELEKA_SERVE_PROFILE=1;;
    T) export LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=2 LELEKA_ORIGINAL_SERVE_ADAPT_SWAPS=48;;
    TP) export LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=2 LELEKA_ORIGINAL_SERVE_ADAPT_SWAPS=48 LELEKA_SERVE_PROFILE=1;;
    TW) export LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=2;;
    TWP) export LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=2 LELEKA_SERVE_PROFILE=1;;
    C) export LELEKA_PLE_ON_CHAIN=on LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=2 LELEKA_ORIGINAL_SERVE_ADAPT_SWAPS=48;;
    CP) export LELEKA_PLE_ON_CHAIN=on LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=2 LELEKA_ORIGINAL_SERVE_ADAPT_SWAPS=48 LELEKA_SERVE_PROFILE=1;;
    T1) export LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=1 LELEKA_ORIGINAL_SERVE_ADAPT_SWAPS=48;;
    T1P) export LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=1 LELEKA_ORIGINAL_SERVE_ADAPT_SWAPS=48 LELEKA_SERVE_PROFILE=1;;
    DTR) export LELEKA_TRACE_DRAFT=1;;
    WTR) export LELEKA_PLE_ON_CHAIN=on LELEKA_TRACE_DRAFT=1;;
    *) echo "unknown variant $v"; continue;;
  esac
  [ $CUPTI = 1 ] && export CUDA_INJECTION64_PATH=$DRT/tools/libleleka_cupti_trace.so LELEKA_CUPTI_TRIGGER=$D/cupti.trigger LCT_MAX_SECONDS=60 LD_LIBRARY_PATH=$DRT/cupti/lib:$LD_LIBRARY_PATH
  export LELEKA_SPEC_STATS=1
  : >"$ST/logs/engine.log" 2>/dev/null
  nvidia-smi --query-gpu=timestamp,temperature.gpu,clocks.sm,clocks.mem,power.draw,utilization.gpu,memory.used,memory.free --format=csv -lms 1000 >"$D/mon.csv" 2>/dev/null & MON_PID=$!
  log "variant $v: leleka up --foreground"
  t0=$(date +%s)
  setsid "$BIN/leleka" up --foreground $COMMON --timeout-s 1800 >"$D/up-foreground.txt" 2>&1 &
  SUP_PID=$!
  ready=0
  for _ in $(seq 1 700); do "$PFX/bin/leleka" status --state-dir "$ST" >/dev/null 2>&1 && { ready=1; break; }; kill -0 "$SUP_PID" 2>/dev/null || break; sleep 3; done
  [ $ready = 1 ] || { log "variant $v NOT READY"; tail -20 "$D/up-foreground.txt" | cut -c1-240; stop_stack; kill "$MON_PID" 2>/dev/null; continue; }
  log "ready after $(( $(date +%s) - t0 )) s"
  "$PFX/bin/leleka" status --state-dir "$ST" --json >"$D/status.json" 2>&1
  args=(); for c in $CELLS; do args+=(--cell "$c"); done
  [ $CUPTI = 1 ] && { cupti_watch "$D/replay.jsonl" "$D/cupti.trigger" "$D" "${HR_TRIG_LINES:-10 19 28}" & WATCH_PID=$!; }
  python3 -I "$PL/tools/${PF_CLIENT:-replay_hash.py}" "${args[@]}" --url http://127.0.0.1:8081 --model qwen-iq3 --key-file "$ST/api-key" --out "$D/replay.jsonl" --max-requests "$MAXR" >"$D/replay.out" 2>&1
  log "replay rc=$? $(wc -l <"$D/replay.jsonl") requests"
  if [ $CUPTI = 1 ]; then want=$(echo ${HR_TRIG_LINES:-10 19 28} | wc -w); for _ in $(seq 1 90); do [ "$(ls "$D"/win-r*.done 2>/dev/null | wc -l)" -ge "$want" ] && break; sleep 1; done; kill "$WATCH_PID" 2>/dev/null; fi
  cp "$ST/logs/engine.log" "$D/engine.log" 2>/dev/null; cp "$ST/logs/requests.log" "$D/requests.log" 2>/dev/null
  # arm guard, checked on the engine log of the arm that ran: the placement line must be the owner default; the switch lines must match the arm
  META=$(grep -a "leleka-serve meta: config" "$D/engine.log" | tail -1 | grep -o "expert_per_layer=[0-9]* expert_profile=[0-9]* pcie_frac=[0-9.]*")
  WANT="expert_per_layer=0 expert_profile=1 pcie_frac=0.65"
  ONCHAIN=$(grep -a -c "leleka-serve ple-on-chain: mode=" "$D/engine.log"); MISMATCH=$(grep -a -c "leleka-ple-on-chain: MISMATCH" "$D/engine.log")
  VERIFIED=$(grep -a -c "leleka-ple-on-chain: verified" "$D/engine.log"); SWAPOFF=$(grep -a -c "leleka-serve swap-wait: off" "$D/engine.log")
  TIER=$(grep -a "expert tier adaptation:" "$D/engine.log" | tail -1 | grep -o "every [0-9]* rounds, up to [0-9]* swaps")
  echo "$META ple_on_chain_lines=$ONCHAIN verified_lines=$VERIFIED mismatch_lines=$MISMATCH swap_wait_off_lines=$SWAPOFF tier=[$TIER]" >"$D/arm-meta.txt"
  BAD=""
  [ "$META" = "$WANT" ] || BAD="placement [$META]"
  case $vb in
    W|WP|WC|WTR|C|CP) [ "$ONCHAIN" -ge 1 ] || BAD="$BAD no ple-on-chain line";;
    WV) [ "$VERIFIED" -ge 1 ] || BAD="$BAD no verified line";;
    D|DT|DP|DC|DCT|DTR) [ "$ONCHAIN" -eq 0 ] || BAD="$BAD ple-on-chain line in a control arm";;
    S|SP) [ "$SWAPOFF" -ge 1 ] || BAD="$BAD no swap-wait line";;
  esac
  case $vb in T|TP|C|CP) [ "$TIER" = "every 2 rounds, up to 48 swaps" ] || BAD="$BAD tier [$TIER]";; T1|T1P) [ "$TIER" = "every 1 rounds, up to 48 swaps" ] || BAD="$BAD tier [$TIER]";; TW|TWP) [ "$TIER" = "every 2 rounds, up to 96 swaps" ] || BAD="$BAD tier [$TIER]";; *) [ -z "$TIER" ] || [ "$TIER" = "every 4 rounds, up to 96 swaps" ] || BAD="$BAD tier [$TIER]";; esac   # releases before the line existed print none
  [ "$MISMATCH" -eq 0 ] || BAD="$BAD MISMATCH lines: $MISMATCH"
  if [ -n "$BAD" ]; then log "variant $v INVALID (arm guard):$BAD"; touch "$D/INVALID"; else log "variant $v arm guard ok: $META on_chain=$ONCHAIN verified=$VERIFIED swapoff=$SWAPOFF"; fi
  stop_stack; kill "$MON_PID" 2>/dev/null; MON_PID=
  sleep 5
done
log "done"
