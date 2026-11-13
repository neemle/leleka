#!/usr/bin/env bash
# Prefill fixed-latency A/B driver (docs/prefill-throughput.md, "Prefill fixed latency per request"): a copy of the speed program's spd_ab_job.sh
# (scripts/e2e/codex/speed) that runs against its own package, state and prefix directories, so it never touches the codex-compare release state.
# The SAME recorded Codex prompts are replayed through the packaged stack; a variant is named NAME or NAME.BLOCK (A.1 L.1 L.2 A.2 ...), BLOCK only names the output directory.
# replay_hash.py (next to this file in the server tools dir) records the sha256 of each request's output.
# HOLDER JOB (inherits the sealed KAR memfd). Test tooling, never in serving.
#   PF_VARIANTS  space separated variant names (default "A L")
#   PF_CELLS     recorded cells to replay, in order (default VANL/nestng-crm-r2 of the codex-compare run)
#   PF_OUT       result directory (default $PL/runs/main)
#   PF_MAX       requests per cell (default all)
#   PF_ROOT      the task directory (default /data/leleka-e2e/prefill-latency): pkg/bin (binaries under test), state/, prefix/, tools/
#   PF_CLIENT    the client script in the tools directory (default replay_hash.py; pf_probe.py = the empty-request probe of ledger rows A1-A3)
#   PF_PKG       the package directory (default $PF_ROOT/pkg): bin/ and SHA256SUMS; lets a second build run next to the first
# Variants (engine environment of the `leleka up` process):
#   A   shipped (the prompt loan is the full 8192-row loan for every chunk)
#   L   the prompt loan ladder: LELEKA_PREFILL_LOAN_TIERS=1 (a chunk of at most 512 / 2048 rows borrows and refills a smaller loan)
#   AR  as A with LELEKA_TRACE_PREFILL_R=1: one PREFILL-R line (FNV-1a of every bit of the chunk's final residual) per chunk, the identity record
#   LR  as L with LELEKA_TRACE_PREFILL_R=1
#   P   as A with the step profile (LELEKA_SERVE_PROFILE=1: one `DBG profile request` line of host spans per request)
#   LP  as L with the step profile
#   LT  as L with the bring-up trace (LELEKA_BRINGUP_TRACE=1: the driver error behind a failed chunk)
#   C   as A with the draft chain pipeline (LELEKA_DRAFT_CHAIN_PIPELINE=1: the chain steps enqueued back to back, one drain)
#   DT  as A with LELEKA_TRACE_DRAFT=1 (the draft-round identity lines)  MC  draft check merge (LELEKA_DRAFT_CHECK_MERGE=1)  MT = MC + DT  MCP = MC + profile
#   RG  decode graph reuse across requests (LELEKA_DECODE_GRAPH_REUSE=1)  RGP = RG + profile  RGT = RG + draft trace
#   GT  prefill GDN tensor-core scan (LELEKA_PREFILL_GDN_TC=1, EXPERIMENTAL, lossy)  GTP = GT + profile  GTD = GT + draft trace
#   PF/PA parking fast / async (+P: with profile)   X = chain pipeline + check merge + parking fast (the group of host/draft switches)  XT = X + DT
#   CP  as C with the step profile    AP  as A with the step profile (the pair for the host spans of the draft)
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
log() { echo "[pf $(date -u +%T)] $*"; }
note() { echo "[$(date -u +%FT%TZ)] [DEV prefill-latency] $*" >>/data/leleka-e2e/decode/notes.md; }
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
AS=$CMP/ours-assets
# select_package <package dir> <release tag or empty> <state dir> <prefix dir>: sets PKG ST PFX BIN and verifies (and for a release layout prepares) that package
select_package() {
  PKG=$1; local tag=$2; ST=$3; PFX=$4; BIN=$PKG/bin
  # release layout (tag = <12 hex>): the package is the unpacked release tarball, identity by PROVENANCE git_commit, state and prefix prepared here once
  if [ -n "$tag" ]; then
    python3 -I "$PL/tools/prov_commit.py" "$PKG/PROVENANCE.json" "$tag" >/dev/null || { echo "package PROVENANCE git_commit does not match $tag"; exit 5; }
    (cd "$PKG" && sha256sum -c SHA256SUMS >/dev/null 2>&1) || { echo "the release files do not match $PKG/SHA256SUMS"; exit 5; }
    log "release package: commit $(python3 -I "$PL/tools/prov_commit.py" "$PKG/PROVENANCE.json" "$tag"), files verified against SHA256SUMS"
    if [ ! -f "$ST/leleka.json" ]; then mkdir -p "$ST" "$PFX"; timeout 3000 "$BIN/leleka" up --mode none --assets $AS --state-dir $ST --prefix $PFX --bin-src $BIN --cublas-dir $CUBLAS --trust-archive --kar-fd $FD >"$RUN/up-prepare-$(basename "$PKG").txt" 2>&1; log "up --mode none rc=$?"; fi
  fi
  [ -x "$BIN/leleka" ] && [ -f "$ST/leleka.json" ] || { echo "the prefill-latency package or state is not prepared"; exit 3; }
  [ -n "$tag" ] || (cd "$BIN" && sha256sum -c ../SHA256SUMS >/dev/null 2>&1) || { echo "the package binaries do not match $PKG/SHA256SUMS"; exit 3; }
}
# Package arms (PF_ARMS="base new"): the variants run different packages, e.g. a kernel A/B where the two arms are two releases of the same tree with and without the change.
# Per arm NAME: PF_ARM_NAME_PKG, PF_ARM_NAME_TAG, PF_ARM_NAME_STATE, PF_ARM_NAME_PREFIX; per variant letter V: PF_ARM_OF_V=NAME. Without PF_ARMS the single package of PF_PKG is used.
declare -A ARM_PKG ARM_TAG ARM_ST ARM_PFX
PFX_ALL=""
if [ -n "${PF_ARMS:-}" ]; then
  for arm in $PF_ARMS; do
    kp=PF_ARM_${arm}_PKG; kt=PF_ARM_${arm}_TAG; ks=PF_ARM_${arm}_STATE; kx=PF_ARM_${arm}_PREFIX
    select_package "${!kp:?$kp}" "${!kt:?$kt}" "${!ks:?$ks}" "${!kx:?$kx}"
    ARM_PKG[$arm]=$PKG; ARM_TAG[$arm]=${!kt}; ARM_ST[$arm]=$ST; ARM_PFX[$arm]=$PFX; PFX_ALL="$PFX_ALL $PFX"
  done
else
  select_package "${PF_PKG:-$PL/pkg}" "${PF_RELEASE_TAG:-}" "${PF_STATE:-$PL/state}" "${PF_PREFIX:-$PL/prefix}"
  PFX_ALL=$PFX
fi
got=0; for _ in $(seq 1 4320); do if mkdir "$LOCK" 2>/dev/null; then echo "prefill-latency $(date -u +%FT%TZ) $RUN" >"$LOCK/owner"; got=1; break; fi; sleep 5; done
[ $got = 1 ] || { echo "GPU lock held by: $(cat $LOCK/owner 2>/dev/null)"; exit 3; }
SUP_PID=; MON_PID=
stop_stack() { if [ -n "$SUP_PID" ] && kill -0 "$SUP_PID" 2>/dev/null; then kill -TERM "$SUP_PID" 2>/dev/null; for _ in $(seq 1 120); do kill -0 "$SUP_PID" 2>/dev/null || break; sleep 2; done; fi; SUP_PID=; }
cleanup() { stop_stack; [ -n "$MON_PID" ] && kill "$MON_PID" 2>/dev/null; for px in $PFX_ALL; do pkill -KILL -f "$px/bin/" 2>/dev/null; done; sleep 3; rm -f "$LOCK/owner"; rmdir "$LOCK" 2>/dev/null; note "prefill-latency job ended: $RUN"; }
trap cleanup EXIT
note "prefill-latency job started: variants [$VARS] cells [$CELLS] out $RUN"
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ] || { echo "something uses the GPU"; exit 3; }
export LD_LIBRARY_PATH=$CUBLAS:$HOME/cuda-toolkits/13.2.2/lib64:${LD_LIBRARY_PATH:-}
for v in $VARS; do
  D=$RUN/$v; mkdir -p "$D"; vb=${v%%.*}
  if [ -n "${PF_ARMS:-}" ]; then
    of=PF_ARM_OF_$vb; arm=${!of:?variant $vb has no $of}
    PKG=${ARM_PKG[$arm]}; ST=${ARM_ST[$arm]}; PFX=${ARM_PFX[$arm]}; BIN=$PKG/bin
  fi
  COMMON="--assets $AS --state-dir $ST --prefix $PFX --bin-src $BIN --cublas-dir $CUBLAS --trust-archive --kar-fd $FD"
  [ -f "$D/replay.jsonl" ] && { log "variant $v already done: skipped"; continue; }
  unset LELEKA_PREFILL_LOAN_TIERS LELEKA_TRACE_PREFILL_R LELEKA_SERVE_PROFILE STRATA_VERIFY_PROFILE LELEKA_REFILL_DEFER LELEKA_BRINGUP_TRACE LELEKA_DRAFT_CHAIN_PIPELINE LELEKA_PREFIX_PARK_FAST LELEKA_PREFIX_PARK_ASYNC LELEKA_DRAFT_CHECK_MERGE LELEKA_TRACE_DRAFT LELEKA_PREFILL_GDN_TC LELEKA_DECODE_GRAPH_REUSE LELEKA_PREFILL_DIAG_SKIP_EXPERT_DMA LELEKA_PREFILL_ROUTE_TRACE STRATA_PREFILL_STREAM_MIN LELEKA_PREFILL_RING_PREFETCH LELEKA_PREFILL_RING_PREFETCH_WINDOW LELEKA_PREFILL_RING_PREFETCH_DETACH LELEKA_ORIGINAL_SERVE_PCIE_FRAC LELEKA_ORIGINAL_SERVE_EXPERT_PER_LAYER LELEKA_ORIGINAL_SERVE_PCIE_MODE LELEKA_REFILL_BATCH LELEKA_REFILL_DEFER LELEKA_TRACE_DRIVER_ERRORS
  PROF_OFF=""; PROF_SET=""   # profile engine_env keys to drop / set for this variant (the built-in profile OVERRIDES the shell env of the engine since pkg-s14)
  case $vb in
    A) ;;   # = the built-in profile as shipped (checks merge, park fast, graph reuse, stream 1536, loan tiers are ON in it)
    L) export LELEKA_PREFILL_LOAN_TIERS=1;;
    AR) export LELEKA_TRACE_PREFILL_R=1;;
    LR) export LELEKA_PREFILL_LOAN_TIERS=1 LELEKA_TRACE_PREFILL_R=1;;
    P) export LELEKA_SERVE_PROFILE=1;;
    LP) export LELEKA_PREFILL_LOAN_TIERS=1 LELEKA_SERVE_PROFILE=1;;
    LT) export LELEKA_PREFILL_LOAN_TIERS=1 LELEKA_BRINGUP_TRACE=1;;
    C) export LELEKA_DRAFT_CHAIN_PIPELINE=1;;
    CP) export LELEKA_DRAFT_CHAIN_PIPELINE=1 LELEKA_SERVE_PROFILE=1;;
    AP) export LELEKA_SERVE_PROFILE=1;;
    SP1) export STRATA_PREFILL_STREAM_MIN=1024 LELEKA_SERVE_PROFILE=1;;  # chunks of 1024+ rows use the expert stream (vanilla default)
    SP2) export STRATA_PREFILL_STREAM_MIN=256 LELEKA_SERVE_PROFILE=1;;
    SR) export STRATA_PREFILL_STREAM_MIN=1536 LELEKA_TRACE_PREFILL_R=1;;
    # the stream threshold of the 5090 profiles is part of the base for the prefetch and refill-batch arms
    FR) export STRATA_PREFILL_STREAM_MIN=1536 LELEKA_TRACE_PREFILL_R=1;;
    FP) export STRATA_PREFILL_STREAM_MIN=1536 LELEKA_SERVE_PROFILE=1;;
    PE) export STRATA_PREFILL_STREAM_MIN=1536 LELEKA_PREFILL_RING_PREFETCH=1 LELEKA_TRACE_PREFILL_R=1 LELEKA_TRACE_DRIVER_ERRORS=1;;
    PED) export STRATA_PREFILL_STREAM_MIN=1536 LELEKA_PREFILL_RING_PREFETCH=1 LELEKA_PREFILL_RING_PREFETCH_DETACH=1 LELEKA_TRACE_PREFILL_R=1 LELEKA_TRACE_DRIVER_ERRORS=1;;
    PEDP) export STRATA_PREFILL_STREAM_MIN=1536 LELEKA_PREFILL_RING_PREFETCH=1 LELEKA_PREFILL_RING_PREFETCH_DETACH=1 LELEKA_SERVE_PROFILE=1;;
    PEP) export STRATA_PREFILL_STREAM_MIN=1536 LELEKA_PREFILL_RING_PREFETCH=1 LELEKA_SERVE_PROFILE=1;;
    PET) export STRATA_PREFILL_STREAM_MIN=1536 LELEKA_PREFILL_RING_PREFETCH=1 LELEKA_TRACE_DRIVER_ERRORS=1 LELEKA_SERVE_PROFILE=1;;
    RB) export STRATA_PREFILL_STREAM_MIN=1536 LELEKA_REFILL_BATCH=1 LELEKA_TRACE_PREFILL_R=1;;
    RBP) export STRATA_PREFILL_STREAM_MIN=1536 LELEKA_REFILL_BATCH=1 LELEKA_SERVE_PROFILE=1;;
    SRP) export STRATA_PREFILL_STREAM_MIN=1536 LELEKA_SERVE_PROFILE=1;;
    APR) export LELEKA_SERVE_PROFILE=1 LELEKA_PREFILL_ROUTE_TRACE=1;;
    RG) export LELEKA_DECODE_GRAPH_REUSE=1;;
    RGP) export LELEKA_DECODE_GRAPH_REUSE=1 LELEKA_SERVE_PROFILE=1;;
    RGT) export LELEKA_DECODE_GRAPH_REUSE=1 LELEKA_TRACE_DRAFT=1;;
    GT) export LELEKA_PREFILL_GDN_TC=1;;
    GTP) export LELEKA_PREFILL_GDN_TC=1 LELEKA_SERVE_PROFILE=1;;
    GTD) export LELEKA_PREFILL_GDN_TC=1 LELEKA_TRACE_DRAFT=1;;
    DT) export LELEKA_TRACE_DRAFT=1;;
    MC) export LELEKA_DRAFT_CHECK_MERGE=1;;
    MT) export LELEKA_DRAFT_CHECK_MERGE=1 LELEKA_TRACE_DRAFT=1;;
    MCP) export LELEKA_DRAFT_CHECK_MERGE=1 LELEKA_SERVE_PROFILE=1;;
    X) export LELEKA_DRAFT_CHAIN_PIPELINE=1 LELEKA_DRAFT_CHECK_MERGE=1 LELEKA_PREFIX_PARK_FAST=1;;
    XT) export LELEKA_DRAFT_CHAIN_PIPELINE=1 LELEKA_DRAFT_CHECK_MERGE=1 LELEKA_PREFIX_PARK_FAST=1 LELEKA_TRACE_DRAFT=1;;
    Y) export LELEKA_DRAFT_CHECK_MERGE=1 LELEKA_PREFIX_PARK_FAST=1 LELEKA_DECODE_GRAPH_REUSE=1;;
    # the complete prefill/host set of the 5090 profiles: check merge + park fast + graph reuse + expert stream from 1536 rows
    Z) export LELEKA_DRAFT_CHECK_MERGE=1 LELEKA_PREFIX_PARK_FAST=1 LELEKA_DECODE_GRAPH_REUSE=1 STRATA_PREFILL_STREAM_MIN=1536;;
    # V5/V7 probes (profiled, placement-class: CPU and GPU round an expert differently): PCIe share and PCIe mode
    # tier layout: vanilla fills the profile in global rank order, the 5090 profiles give every layer the same quota (254 slots); placement-class
    # candidate of the 2026-11-12 group A/B: per-layer quota off (global rank fill) + PCIe share 0.65, profile keys (no tracing flag: throughput arm); AT = the A/A twin of A (same environment)
    QN) PROF_SET="LELEKA_ORIGINAL_SERVE_EXPERT_PER_LAYER=no LELEKA_ORIGINAL_SERVE_PCIE_FRAC=0.65";;
    AT) ;;
    # release 83bdd85bb482+ (owner default quota=no + PCIe 0.65 in the profile): D = shipped default, PT = D + the per-phase pool thread trace (LELEKA_POOL_TIMING=layers, `pool-layer` lines)
    D) ;;
    # CPU kernel A/B (package arms): B = release without the kernel change, K = with it, BT = A/A twin of B; the profile is the release default for all three
    B|BT|K) ;;
    PT|PTB|PTK) export LELEKA_POOL_TIMING=layers;;
    # ring prefetch group A/B (shipped stream 1536 is in the profile): RP = prefetch on (K 150, window 8, drains context-wide); AD = base with the same driver-error trace flag (prints only on a refusal when the prefetch is off); ADT = A/A twin of AD
    RP) export LELEKA_PREFILL_RING_PREFETCH=1 LELEKA_TRACE_DRIVER_ERRORS=1;;
    AD|ADT) export LELEKA_TRACE_DRIVER_ERRORS=1;;
    GLP) PROF_SET="LELEKA_ORIGINAL_SERVE_EXPERT_PER_LAYER=no"; export LELEKA_SERVE_PROFILE=1;;
    # the stage-start state: the profile without the prefill/host set of this stage (loan tiers, check merge, park fast, graph reuse, stream 1536)
    A0) PROF_OFF="LELEKA_PREFILL_LOAN_TIERS LELEKA_DRAFT_CHECK_MERGE LELEKA_PREFIX_PARK_FAST LELEKA_DECODE_GRAPH_REUSE STRATA_PREFILL_STREAM_MIN";;
    A0P) PROF_OFF="LELEKA_PREFILL_LOAN_TIERS LELEKA_DRAFT_CHECK_MERGE LELEKA_PREFIX_PARK_FAST LELEKA_DECODE_GRAPH_REUSE STRATA_PREFILL_STREAM_MIN"; export LELEKA_SERVE_PROFILE=1;;
    Q55) export LELEKA_ORIGINAL_SERVE_PCIE_FRAC=0.55 LELEKA_SERVE_PROFILE=1;;
    Q65) export LELEKA_ORIGINAL_SERVE_PCIE_FRAC=0.65 LELEKA_SERVE_PROFILE=1;;
    Q75) export LELEKA_ORIGINAL_SERVE_PCIE_FRAC=0.75 LELEKA_SERVE_PROFILE=1;;
    Q35) export LELEKA_ORIGINAL_SERVE_PCIE_FRAC=0.35 LELEKA_SERVE_PROFILE=1;;
    QK) export LELEKA_ORIGINAL_SERVE_PCIE_MODE=kernel LELEKA_SERVE_PROFILE=1;;
    YP) export LELEKA_DRAFT_CHECK_MERGE=1 LELEKA_PREFIX_PARK_FAST=1 LELEKA_DECODE_GRAPH_REUSE=1 STRATA_PREFILL_STREAM_MIN=1536 LELEKA_SERVE_PROFILE=1;;
    YRP) export LELEKA_DRAFT_CHECK_MERGE=1 LELEKA_PREFIX_PARK_FAST=1 LELEKA_DECODE_GRAPH_REUSE=1 LELEKA_REFILL_DEFER=1 STRATA_PREFILL_STREAM_MIN=1536 LELEKA_SERVE_PROFILE=1;;
    DSP) export LELEKA_PREFILL_DIAG_SKIP_EXPERT_DMA=40000 LELEKA_SERVE_PROFILE=1;;  # diagnostic, WRONG outputs: how much of moe.ring is bytes
    PF) export LELEKA_PREFIX_PARK_FAST=1;;
    PA) export LELEKA_PREFIX_PARK_FAST=1 LELEKA_PREFIX_PARK_ASYNC=1;;
    PFP) export LELEKA_PREFIX_PARK_FAST=1 LELEKA_SERVE_PROFILE=1;;
    PAP) export LELEKA_PREFIX_PARK_FAST=1 LELEKA_PREFIX_PARK_ASYNC=1 LELEKA_SERVE_PROFILE=1;;
    *) echo "unknown variant $v"; continue;;
  esac
  export LELEKA_SPEC_STATS=1
  PROFARG=""
  if [ -n "$PROF_OFF$PROF_SET" ]; then
    "$BIN/leleka" profiles show rtx5090-32g | PROF_OFF="$PROF_OFF" PROF_SET="$PROF_SET" python3 -I -c 'import json,os,sys; p=json.load(sys.stdin); e=p["engine_env"]; [e.pop(k,None) for k in os.environ["PROF_OFF"].split()]; [e.__setitem__(*kv.split("=",1)) for kv in os.environ["PROF_SET"].split()]; json.dump(p,open(sys.argv[1],"w"),indent=1)' "$D/profile.json" && PROFARG="--profile $D/profile.json"
    log "variant $v: profile override off=[$PROF_OFF] set=[$PROF_SET]"
  fi
  : >"$ST/logs/engine.log" 2>/dev/null
  nvidia-smi --query-gpu=timestamp,temperature.gpu,clocks.sm,clocks.mem,power.draw,utilization.gpu,memory.used,memory.free --format=csv -lms 1000 >"$D/mon.csv" 2>/dev/null & MON_PID=$!
  log "variant $v: leleka up --foreground"
  t0=$(date +%s)
  setsid "$BIN/leleka" up --foreground $COMMON $PROFARG --timeout-s 1800 >"$D/up-foreground.txt" 2>&1 &
  SUP_PID=$!
  ready=0
  for _ in $(seq 1 700); do "$PFX/bin/leleka" status --state-dir "$ST" >/dev/null 2>&1 && { ready=1; break; }; kill -0 "$SUP_PID" 2>/dev/null || break; sleep 3; done
  [ $ready = 1 ] || { log "variant $v NOT READY"; tail -20 "$D/up-foreground.txt" | cut -c1-240; stop_stack; kill "$MON_PID" 2>/dev/null; continue; }
  log "ready after $(( $(date +%s) - t0 )) s"
  "$PFX/bin/leleka" status --state-dir "$ST" --json >"$D/status.json" 2>&1
  args=(); for c in $CELLS; do args+=(--cell "$c"); done
  python3 -I "$PL/tools/${PF_CLIENT:-replay_hash.py}" "${args[@]}" --url http://127.0.0.1:8081 --model qwen-iq3 --key-file "$ST/api-key" --out "$D/replay.jsonl" --max-requests "$MAXR" >"$D/replay.out" 2>&1
  log "replay rc=$? $(wc -l <"$D/replay.jsonl") requests"
  cp "$ST/logs/engine.log" "$D/engine.log" 2>/dev/null; cp "$ST/logs/requests.log" "$D/requests.log" 2>/dev/null
  # arm guard (placement arms): the meta line of the engine log must show the share and the layout this arm asked for; a mismatch marks the block INVALID
  META=$(grep -a "leleka-serve meta: config" "$D/engine.log" | tail -1 | grep -o "expert_per_layer=[0-9]* expert_profile=[0-9]* pcie_frac=[0-9.]*")
  case $vb in QN) WANT="expert_per_layer=0 expert_profile=1 pcie_frac=0.65";; A|AT) WANT="expert_per_layer=1 expert_profile=1 pcie_frac=0.45";; D|PT|PTB|PTK|B|BT|K) WANT="expert_per_layer=0 expert_profile=1 pcie_frac=0.65";; *) WANT="";; esac
  # the engine log is a bounded tail: with a long trace the start (the meta line) is gone; the same keys are then read from the `engine environment` line of up-foreground.txt
  if [ -z "$META" ]; then
    ENVL=$(grep -a "engine environment" "$D/up-foreground.txt" | head -1)
    EPL=$(echo "$ENVL" | grep -o "EXPERT_PER_LAYER=[a-z]*" | cut -d= -f2); PCF=$(echo "$ENVL" | grep -o "PCIE_FRAC=[0-9.]*" | cut -d= -f2)
    case $EPL in no) EPLN=0;; yes) EPLN=1;; *) EPLN=x;; esac
    echo "$ENVL" | grep -q "EXPERT_PROFILE=" && EPR=1 || EPR=0
    META="expert_per_layer=$EPLN expert_profile=$EPR pcie_frac=$PCF"; log "variant $v: meta line gone from the bounded engine log, arm keys read from the engine environment line"
  fi
  RPN=$(grep -a -c "RING-PREFETCH layer" "$D/engine.log"); RFN=$(grep -a -c "RING-REFUSE" "$D/engine.log")
  case $vb in RP) [ "$RPN" -gt 100 ] || WANT="ring-prefetch-lines>100";; AD|ADT) [ "$RPN" -eq 0 ] || WANT="ring-prefetch-lines=0";; esac
  PLN=$(grep -a -c "leleka-serve pool-layer" "$D/engine.log")
  case $vb in PT|PTB|PTK) [ "$PLN" -gt 1000 ] || WANT="pool-layer-lines>1000";; D) [ "$PLN" -eq 0 ] || WANT="pool-layer-lines=0";; esac
  [ "$RFN" -eq 0 ] || { log "variant $v RING-REFUSE lines: $RFN"; touch "$D/INVALID"; }
  RUNSHA=$(sha256sum "$PFX/bin/leleka-inference" 2>/dev/null | cut -d' ' -f1); PKGSHA=$(sha256sum "$BIN/leleka-inference" | cut -d' ' -f1)
  [ -z "${PF_ARMS:-}" ] || [ "$RUNSHA" = "$PKGSHA" ] || { log "variant $v INVALID: the installed leleka-inference ($RUNSHA) is not the package's ($PKGSHA)"; touch "$D/INVALID"; }
  { echo "leleka-inference sha256 $RUNSHA package ${PKG}"; grep -a "engine environment" "$D/up-foreground.txt" | head -1 | cut -c1-1500; } >"$D/arm-binary.txt"
  echo "$META ring_prefetch_lines=$RPN pool_layer_lines=$PLN" >"$D/arm-meta.txt"; case $WANT in ring-prefetch-lines*|pool-layer-lines*) META="$WANT-violated:$RPN";; esac; if [ -n "$WANT" ] && { [ "$META" != "$WANT" ] || false; }; then log "variant $v INVALID (arm guard): engine got [$META], arm wants [$WANT]"; touch "$D/INVALID"; else log "variant $v arm guard ok: $META"; fi
  stop_stack; kill "$MON_PID" 2>/dev/null; MON_PID=
  sleep 5
done
log "done"
