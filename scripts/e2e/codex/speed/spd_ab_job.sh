#!/usr/bin/env bash
# Speed program A/B driver (docs/experiments/codex-compare-speed-gap.md): copy of the spd-gap job7 with block names and the lossless variant L.
# The SAME recorded Codex prompts replayed through the release package; a variant is named NAME or NAME.BLOCK (A.1 L.1 L.2 A.2 ...), BLOCK only names the output directory.
# replay_hash.py (next to this file in the server tools dir) records the sha256 of each request's output, the identity record.
# HOLDER JOB (inherits the sealed KAR memfd), like cmp_codex_job.sh with CMP_ARM=ours. Test tooling, never in serving.
#   SPD_VARIANTS  space separated names from the table below (default "A B")
#   SPD_CELLS     recorded cells to replay, in order (default: the two reference cells VANL/nestng-crm-r2 and VANL/ttt-r3 of the codex-compare run)
#   SPD_OUT       result directory (default /data/leleka-e2e/spd-gap/runs/main)
#   SPD_MAX       requests per cell (default all)
# Variants (engine environment is set for the `leleka up` process; a window floor is set with `leleka reconfigure --spec-min-p`, not persisted):
#   A  shipped profile (adaptive window, spec_min_p 0)
#   B  fixed Original window: LELEKA_SPEC_ADAPTIVE=off LELEKA_SPEC=4, spec_min_p 0.5 (what vanilla runs: --spec 4 --spec-min-p 0.5)
#   C  fixed window 4 at spec_min_p 0 (the shipped floor, no adaptive policy)
#   D  adaptive at spec_min_p 0.5
#   P  shipped with the step profile on (LELEKA_SERVE_PROFILE=1, STRATA_VERIFY_PROFILE=1: DBG profile / verify-profile lines per request)
#   PH = PG and QQ = QP: A/A twins (same engine environment under another name) for the A/A control of a group A/B / a CUPTI window pair
#   S  as E, and the replay is repeated once per entry of SPD_TUNES (default "none 0.35 0.30 none 0.35 0.30"): `strata_tune.pcie_frac` per request, files replay-<i>-<tune>.jsonl; the engine log is cut by request count
#   T<NN>[b]  as E with LELEKA_ORIGINAL_SERVE_PCIE_FRAC=0.<NN> (T45 = the shipped 0.45, no override); a trailing b only names a repeat (T45b)
#   K[b]  as T45 (E) with the sm_120 kernel sets on (LELEKA_SM120_ATTN_DAILY, _GU_SWIGLU, _SIDE_MIXER = 1): the vanilla 0.1.50 defaults (docs/upstream.md); a trailing b names a repeat
#   KA[x] as K without SIDE_MIXER (ATTN_DAILY + GU_SWIGLU: byte-identical in the model-free probe and the 243-row replay of 2026-10-29); KS[x] as K with SIDE_MIXER only
#   L  shipped (lossless, tail skip OFF) + sm_120 ATTN_DAILY + GU_SWIGLU (lever 1: byte-identical expected, gate = every out_sha equal to A)
#   FA frozen placement: tier swaps off (LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=0) and the fixed Original window (LELEKA_SPEC_ADAPTIVE=off LELEKA_SPEC=4, floor 0), nothing else; the identity-gate base
#   FL as FA + sm_120 ATTN_DAILY + GU_SWIGLU. The gate is FA.1 vs FA.2 (A/A floor, must be identical) and FA.n vs FL.n (every out_sha equal)
#   G  shipped with a larger GPU budget: `leleka up --gpu-budget-gib 31` (the profile has 30.57 GiB; +0.43 GiB = about +190 expert slots, free VRAM after load about 600 MiB): the upper bound of what ~+200 slots (lever 3) are worth; placement class
#   E  shipped + our EXPERIMENTAL route tail skip (LELEKA_ROUTE_TAIL_SKIP=7 and no cached-share cut-off: LELEKA_ROUTE_TAIL_SKIP_MAX_CACHED=100), lossy
set -uo pipefail
CMP=/data/leleka-e2e/codex-compare
SPD=/data/leleka-e2e/spd-gap
RUN=${SPD_OUT:-$SPD/runs/main}
VARS=${SPD_VARIANTS:-"A B"}
MAXR=${SPD_MAX:-0}
CELLS=${SPD_CELLS:-"$CMP/runs/main/VANL/nestng-crm-r2 $CMP/runs/main/VANL/ttt-r3"}
LOCK=/data/leleka-e2e/gpu.lock
G=$HOME/work/gpu-runs
CUBLAS=$HOME/cuda-toolkits/cublas-12.9.1.4/lib
FD=${LELEKA_STRA169_KAR_FD:-}
mkdir -p "$RUN"
exec > >(tee -a "$RUN/job-$(date -u +%H%M%S).log") 2>&1
DRT=/data/leleka-e2e/draft-round; WIN_S=${SPD_WIN_S:-15}; TRIG_AT=${SPD_TRIG_AT:-28}
# fire CUPTI windows, one per request count of the list $4 (space separated): as soon as the replay output file has that many lines
# (the next request starts at once) and the previous window is finished; the window is named after the request it covers
spd_watch() { for want in $4; do
  for _ in $(seq 1 30000); do n=$(wc -l <"$1" 2>/dev/null || echo 0); [ "${n:-0}" -ge "$want" ] && [ ! -e "$2" ] && break; sleep 0.2; done
  printf '{"seconds": %s, "out": "%s/win-r%s", "label": "r%s"}
' "$WIN_S" "$3" "$((n+1))" "$((n+1))" >"$2.tmp" && mv "$2.tmp" "$2"
  for _ in $(seq 1 600); do [ -e "$3/win-r$((n+1)).done" ] && break; sleep 0.5; done
done; }
log() { echo "[spd $(date -u +%T)] $*"; }
note() { echo "[$(date -u +%FT%TZ)] [DEV spd-gap] $*" >>/data/leleka-e2e/decode/notes.md; }
readlink "/proc/self/fd/$FD" 2>/dev/null | grep -q '^/memfd:' || { echo "needs the holder's sealed memfd"; exit 3; }
# Guard (as pf_ab_job.sh): the shipped profiles read only the PLE extents (~15 GiB). A holder that sealed the whole archive makes `leleka up` refuse
# ("a second copy of model bytes") and inflates host memory: restart the lab holder sparse and queue this job again.
ALLOC_GIB=$(( $(stat -L -c %b "/proc/self/fd/$FD") / 2097152 ))
if [ "${SPD_ALLOW_FULL_MEMFD:-0}" != 1 ] && [ "$ALLOC_GIB" -gt "${SPD_MEMFD_MAX_GIB:-20}" ]; then
  JOBF=$(ls "$G"/holder2/jobs/*.running 2>/dev/null | head -1); JOBN=$(basename "${JOBF%.running}")
  [ -n "$JOBN" ] || { echo "memfd is not sparse ($ALLOC_GIB GiB) and the queue entry of this job is unknown"; exit 3; }
  echo "[spd] memfd is not sparse ($ALLOC_GIB GiB > ${SPD_MEMFD_MAX_GIB:-20}): restarting the lab holder sparse and queueing $JOBN again"
  touch "$G/holder2/jobs/STOP"
  ( eval "exec ${FD}>&-"; setsid nohup bash /data/leleka-e2e/prefill-latency/tools/pf_sparse_requeue.sh "$JOBN" > "/data/leleka-e2e/spd-gap/window-requeue-$JOBN.launch" 2>&1 < /dev/null & )
  exit 0
fi
[ -d "$G/MODEL.lock" ] || { echo "MODEL.lock is not held"; exit 3; }
SFX=${SPD_TAG:+-$SPD_TAG}   # SPD_TAG=<commit> uses the release layout ours-pkg-<commit>, ours-state-<commit>, ours-prefix-<commit>
P=$CMP/ours-pkg$SFX; AS=$CMP/ours-assets; ST=$CMP/ours-state$SFX; PFX=$CMP/ours-prefix$SFX; BIN=${SPD_BIN:-$P/bin}
[ -x "$BIN/leleka" ] || { echo "no leleka binary in $BIN"; exit 3; }
[ -f "$ST/leleka.json" ] || [ "${SPD_PREPARE:-0}" = 1 ] || { echo "the codex-compare release state is not prepared (SPD_PREPARE=1 prepares it)"; exit 3; }
got=0; for _ in $(seq 1 4320); do if mkdir "$LOCK" 2>/dev/null; then echo "spd-gap $(date -u +%FT%TZ) $RUN" >"$LOCK/owner"; got=1; break; fi; sleep 5; done
[ $got = 1 ] || { echo "GPU lock held by: $(cat $LOCK/owner 2>/dev/null)"; exit 3; }
SUP_PID=; MON_PID=
stop_stack() { if [ -n "$SUP_PID" ] && kill -0 "$SUP_PID" 2>/dev/null; then kill -TERM "$SUP_PID" 2>/dev/null; for _ in $(seq 1 120); do kill -0 "$SUP_PID" 2>/dev/null || break; sleep 2; done; fi; SUP_PID=; }
cleanup() { stop_stack; [ -n "$MON_PID" ] && kill "$MON_PID" 2>/dev/null; pkill -KILL -f "$PFX/bin/" 2>/dev/null; sleep 3; rm -f "$LOCK/owner"; rmdir "$LOCK" 2>/dev/null; note "spd-gap job ended: $RUN"; }
trap cleanup EXIT
note "spd-gap job started: variants [$VARS] cells [$CELLS] out $RUN"
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ] || { echo "something uses the GPU"; exit 3; }
export LD_LIBRARY_PATH=$CUBLAS:$HOME/cuda-toolkits/13.2.2/lib64:${LD_LIBRARY_PATH:-}
COMMON="--assets $AS --state-dir $ST --prefix $PFX --bin-src $BIN --cublas-dir $CUBLAS --trust-archive --kar-fd $FD"
if [ ! -f "$ST/leleka.json" ]; then timeout 3000 "$BIN/leleka" up --mode none $COMMON >"$RUN/up-prepare.txt" 2>&1; log "up --mode none rc=$?"; fi   # SPD_PREPARE=1: state and prefix of a new release layout
for v in $VARS; do
  D=$RUN/$v; mkdir -p "$D"; vb=${v%%.*}
  [ -f "$D/replay.jsonl" ] && { log "variant $v already done: skipped"; continue; }
  unset CUDA_INJECTION64_PATH LELEKA_CUPTI_TRIGGER LCT_MAX_SECONDS LELEKA_ADAPT_TIE_SPREAD LELEKA_ADAPT_DECAY LELEKA_ADAPT_MARGIN LELEKA_ORIGINAL_SERVE_ADAPT_SWAPS LELEKA_REFILL_DEFER LELEKA_ORIGINAL_SERVE_DECODE_RESERVE_MIB LELEKA_ORIGINAL_SERVE_VRAM_RESERVE_MIB LELEKA_BRINGUP_TRACE LELEKA_PREFILL_PROFILE_SYNC LELEKA_ORIGINAL_SERVE_ADAPT_EVERY LELEKA_SM120_ATTN_DAILY LELEKA_SM120_GU_SWIGLU LELEKA_SM120_SIDE_MIXER LELEKA_SM120_SIDE_QSA LELEKA_SM120_SIDE_SHARED LELEKA_DRAFT_FUSED_COMMIT LELEKA_SM120_FUSED_QSA_PRELUDE LELEKA_SM120_FUSED_GDN LELEKA_SM120_GDN_AB_UNROLL LELEKA_SM120_ACCEPT_ON_DEVICE LELEKA_SM120_COMBINE_VEC4 LELEKA_SM120_HEAD_MIX_MULTI LELEKA_SM120_GR_DOWN_FUSED LELEKA_SM120_DOWN_SUB16 LELEKA_SM120_HITS_IN_COMBINE LELEKA_SM120_WAIT_M_ROWS LELEKA_SM120_HEAD_CHAIN_BATCH LELEKA_PROMPT_EMBED_ALIAS LELEKA_ORIGINAL_SERVE_EXPERT_PER_LAYER LELEKA_ORIGINAL_SERVE_PCIE_FRAC LELEKA_ORIGINAL_SERVE_PCIE_AUTO LELEKA_ORIGINAL_SERVE_PCIE_LINK_GBPS LELEKA_SERVE_PROFILE STRATA_VERIFY_PROFILE LELEKA_POOL_TIMING LELEKA_ROUTE_TAIL_SKIP LELEKA_ROUTE_TAIL_SKIP_MAX_CACHED LELEKA_SPEC LELEKA_SPEC_ADAPTIVE LELEKA_SPEC_FLOOR_CEILING LELEKA_SPEC_STATS
  FLOOR=""; UPX=""
  case $vb in
    A) ;;
    L) export LELEKA_SM120_ATTN_DAILY=1 LELEKA_SM120_GU_SWIGLU=1;;
    FA) export LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=0 LELEKA_SPEC_ADAPTIVE=off LELEKA_SPEC=4;;
    FL) export LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=0 LELEKA_SPEC_ADAPTIVE=off LELEKA_SPEC=4 LELEKA_SM120_ATTN_DAILY=1 LELEKA_SM120_GU_SWIGLU=1;;
    B) export LELEKA_SPEC_ADAPTIVE=off LELEKA_SPEC=4; FLOOR=0.5;;
    C) export LELEKA_SPEC_ADAPTIVE=off LELEKA_SPEC=4;;
    D) FLOOR=0.5;;
    G) UPX="--gpu-budget-gib 31";;
    H) export LELEKA_ORIGINAL_SERVE_DECODE_RESERVE_MIB=130 LELEKA_ORIGINAL_SERVE_VRAM_RESERVE_MIB=500;;   # lever 3 upper bound: -370 MiB of reserve = about +190 expert slots (G, a larger --gpu-budget-gib, gained none: the card binds, not the budget)
    W1) export LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=2;;      # tier screening: swap round every 2 verify rounds (default 4)
    W2) export LELEKA_ORIGINAL_SERVE_ADAPT_SWAPS=192;;    # up to 192 swaps per round (default 96)
    W3) export LELEKA_ADAPT_DECAY=0.85;;                  # longer memory of the routing counts (default 0.7)
    W4) export LELEKA_ADAPT_MARGIN=1.0;;                  # swap on a smaller count lead (default 1.5)
    X) export LELEKA_ADAPT_TIE_SPREAD=on;;   # equal-gain swaps share the 96-swap cap across layers (needs a binary with the switch: SPD_BIN)
    C|CL|CM|CN|CE|CT|CF|CU|CQ|CG|CV|CA|CY) [ "$vb" != C ] && export LELEKA_SM120_ATTN_DAILY=1 LELEKA_SM120_GU_SWIGLU=1; { [ "$vb" = CM ] || [ "$vb" = CU ]; } && export LELEKA_SM120_SIDE_MIXER=1; { [ "$vb" = CF ] || [ "$vb" = CU ]; } && export LELEKA_DRAFT_FUSED_COMMIT=on; { [ "$vb" = CN ] || [ "$vb" = CT ] || [ "$vb" = CU ]; } && export LELEKA_SM120_SIDE_QSA=1; { [ "$vb" = CE ] || [ "$vb" = CT ] || [ "$vb" = CU ]; } && export LELEKA_SM120_SIDE_SHARED=1; { [ "$vb" = CQ ] || [ "$vb" = CY ]; } && export LELEKA_SM120_FUSED_QSA_PRELUDE=1; { [ "$vb" = CG ] || [ "$vb" = CY ]; } && export LELEKA_SM120_FUSED_GDN=1; [ "$vb" = CV ] && export LELEKA_SM120_GDN_AB_UNROLL=1; { [ "$vb" = CA ] || [ "$vb" = CY ]; } && export LELEKA_SM120_ACCEPT_ON_DEVICE=1; [ "$vb" = CY ] && export LELEKA_SM120_SIDE_MIXER=1 LELEKA_SM120_SIDE_QSA=1 LELEKA_SM120_SIDE_SHARED=1 LELEKA_DRAFT_FUSED_COMMIT=on; export CUDA_INJECTION64_PATH=$DRT/tools/libleleka_cupti_trace.so LELEKA_CUPTI_TRIGGER=$D/cupti.trigger LCT_MAX_SECONDS=60 LD_LIBRARY_PATH=$DRT/cupti/lib:$LD_LIBRARY_PATH;;   # one CUPTI kernel window (WIN_S seconds) over request SPD_TRIG_AT of the replay; a profiling run, never an A/B arm
    CP|CS|CH|CD|CZ|WD|WH|WW|WZ) export LELEKA_SM120_ATTN_DAILY=1 LELEKA_SM120_GU_SWIGLU=1 LELEKA_SM120_SIDE_MIXER=1 LELEKA_SM120_SIDE_QSA=1 LELEKA_SM120_SIDE_SHARED=1 LELEKA_SM120_FUSED_QSA_PRELUDE=1 LELEKA_DRAFT_FUSED_COMMIT=1; { [ "$vb" = CS ] || [ "$vb" = CZ ]; } && export LELEKA_SM120_COMBINE_VEC4=1; { [ "$vb" = CH ] || [ "$vb" = CZ ]; } && export LELEKA_SM120_HEAD_MIX_MULTI=1; { [ "$vb" = CD ] || [ "$vb" = CZ ]; } && export LELEKA_SM120_GR_DOWN_FUSED=1; { [ "$vb" = WD ] || [ "$vb" = WZ ]; } && export LELEKA_SM120_DOWN_SUB16=1; { [ "$vb" = WH ] || [ "$vb" = WZ ]; } && export LELEKA_SM120_HITS_IN_COMBINE=1; { [ "$vb" = WW ] || [ "$vb" = WZ ]; } && export LELEKA_SM120_WAIT_M_ROWS=1; export CUDA_INJECTION64_PATH=$DRT/tools/libleleka_cupti_trace.so LELEKA_CUPTI_TRIGGER=$D/cupti.trigger LCT_MAX_SECONDS=60 LD_LIBRARY_PATH=$DRT/cupti/lib:$LD_LIBRARY_PATH;;   # CUPTI windows of the 5090 profile set as the profiles now carry it (CP, the control) and CP + one new verify switch each: CS combine vec4 (S11), CH head mix multi (S9), CD fused hc down (U5a), CZ all three; WD down sub16 (D1), WH hits in combine (D2), WW wait M + rows (D3), WZ all three (against CP)
    P) export LELEKA_SERVE_PROFILE=1 STRATA_VERIFY_PROFILE=1;;
    Q) export LELEKA_SERVE_PROFILE=1 LELEKA_BRINGUP_TRACE=1 LELEKA_PREFILL_PROFILE_SYNC=1;;   # per-stage prefill timing (not for A/B pairs: the sync drains change timings)
    M) export LELEKA_SM120_ATTN_DAILY=1 LELEKA_SM120_GU_SWIGLU=1 LELEKA_SM120_SIDE_MIXER=1;;
    N) export LELEKA_SM120_ATTN_DAILY=1 LELEKA_SM120_GU_SWIGLU=1 LELEKA_SM120_SIDE_QSA=1;;      # L + the QSA indexer/query chains on side streams (needs SPD_BIN with the switch)
    E) export LELEKA_SM120_ATTN_DAILY=1 LELEKA_SM120_GU_SWIGLU=1 LELEKA_SM120_SIDE_SHARED=1;;   # L + the shared expert on a side stream
    T) export LELEKA_SM120_ATTN_DAILY=1 LELEKA_SM120_GU_SWIGLU=1 LELEKA_SM120_SIDE_QSA=1 LELEKA_SM120_SIDE_SHARED=1;;   # both   # L + the verify graph's side streams (SIDE_MIXER); base of the pair is L
    U) export LELEKA_SM120_ATTN_DAILY=1 LELEKA_SM120_GU_SWIGLU=1 LELEKA_SM120_SIDE_MIXER=1 LELEKA_SM120_SIDE_QSA=1 LELEKA_SM120_SIDE_SHARED=1;;   # M + the QSA chains + the shared expert: all three side-stream parts (base of the set A/B is M, the 5090 profile default)
    P2) export LELEKA_SM120_ATTN_DAILY=1 LELEKA_SM120_GU_SWIGLU=1 LELEKA_SM120_SIDE_MIXER=1 LELEKA_SM120_SIDE_QSA=1 LELEKA_SM120_SIDE_SHARED=1 LELEKA_DRAFT_FUSED_COMMIT=on;;   # the 5090 profile set (base of the group A/B of the new switches)
    Z) export LELEKA_SM120_ATTN_DAILY=1 LELEKA_SM120_GU_SWIGLU=1 LELEKA_SM120_SIDE_MIXER=1 LELEKA_SM120_SIDE_QSA=1 LELEKA_SM120_SIDE_SHARED=1 LELEKA_DRAFT_FUSED_COMMIT=on LELEKA_SM120_FUSED_QSA_PRELUDE=1 LELEKA_SM120_FUSED_GDN=1 LELEKA_SM120_GDN_AB_UNROLL=1 LELEKA_SM120_ACCEPT_ON_DEVICE=1;;   # profile set + every new verify switch that passed identity (edit the list before queueing)
    PB) export LELEKA_SM120_ATTN_DAILY=1 LELEKA_SM120_GU_SWIGLU=1 LELEKA_SM120_SIDE_MIXER=1 LELEKA_SM120_SIDE_QSA=1 LELEKA_SM120_SIDE_SHARED=1;;   # the 5090 profile set before the prelude, exactly as the profiles carry it (no fused commit): base of the QSA prelude A/B
    ZQ) export LELEKA_SM120_ATTN_DAILY=1 LELEKA_SM120_GU_SWIGLU=1 LELEKA_SM120_SIDE_MIXER=1 LELEKA_SM120_SIDE_QSA=1 LELEKA_SM120_SIDE_SHARED=1 LELEKA_SM120_FUSED_QSA_PRELUDE=1;;   # PB + the QSA prelude: the set the 5090 profiles now carry (group A/B PB against ZQ)
    PN) export LELEKA_SM120_ATTN_DAILY=1 LELEKA_SM120_GU_SWIGLU=1 LELEKA_SM120_SIDE_MIXER=1 LELEKA_SM120_SIDE_QSA=1 LELEKA_SM120_SIDE_SHARED=1 LELEKA_SM120_FUSED_QSA_PRELUDE=1 LELEKA_DRAFT_FUSED_COMMIT=1 LELEKA_SM120_COMBINE_VEC4=1;;   # the 5090 profiles as of 2026-11-11 (prelude, fused commit, combine vec4 on top of PB): the new side of the stage group A/B against PB
    PG|PH) export LELEKA_SM120_ATTN_DAILY=1 LELEKA_SM120_GU_SWIGLU=1 LELEKA_SM120_SIDE_MIXER=1 LELEKA_SM120_SIDE_QSA=1 LELEKA_SM120_SIDE_SHARED=1 LELEKA_SM120_FUSED_QSA_PRELUDE=1 LELEKA_DRAFT_FUSED_COMMIT=1 LELEKA_SM120_COMBINE_VEC4=1 LELEKA_SM120_DOWN_SUB16=1 LELEKA_SM120_HITS_IN_COMBINE=1;;   # PN + D1 and D2: the 5090 profiles as of 2026-11-11 (final set of the stage), against PB
    PA) export LELEKA_SM120_ATTN_DAILY=1 LELEKA_SM120_GU_SWIGLU=1 LELEKA_SM120_SIDE_MIXER=1 LELEKA_SM120_SIDE_QSA=1 LELEKA_SM120_SIDE_SHARED=1 LELEKA_SM120_FUSED_QSA_PRELUDE=1 LELEKA_DRAFT_FUSED_COMMIT=1 LELEKA_SM120_COMBINE_VEC4=1 LELEKA_SM120_DOWN_SUB16=1 LELEKA_SM120_HITS_IN_COMBINE=1 LELEKA_ORIGINAL_SERVE_PCIE_AUTO=on;;   # PG + the VANL PcieAuto share controller (placement class; needs a binary with the switch)
    QP|QQ|QT) export LELEKA_SM120_ATTN_DAILY=1 LELEKA_SM120_GU_SWIGLU=1 LELEKA_SM120_SIDE_MIXER=1 LELEKA_SM120_SIDE_QSA=1 LELEKA_SM120_SIDE_SHARED=1 LELEKA_SM120_FUSED_QSA_PRELUDE=1 LELEKA_DRAFT_FUSED_COMMIT=1 LELEKA_SM120_COMBINE_VEC4=1 LELEKA_SM120_DOWN_SUB16=1 LELEKA_SM120_HITS_IN_COMBINE=1; [ "$vb" = QT ] && export LELEKA_SM120_HEAD_CHAIN_BATCH=1; export CUDA_INJECTION64_PATH=$DRT/tools/libleleka_cupti_trace.so LELEKA_CUPTI_TRIGGER=$D/cupti.trigger LCT_MAX_SECONDS=60 LD_LIBRARY_PATH=$DRT/cupti/lib:$LD_LIBRARY_PATH;;   # CUPTI windows of the final profile set (QP, control) and + the batched head chain (QT, R8)
    RP|RC|RD|SP|SC) export LELEKA_SM120_ATTN_DAILY=1 LELEKA_SM120_GU_SWIGLU=1 LELEKA_SM120_SIDE_MIXER=1 LELEKA_SM120_SIDE_QSA=1 LELEKA_SM120_SIDE_SHARED=1 LELEKA_SM120_FUSED_QSA_PRELUDE=1 LELEKA_DRAFT_FUSED_COMMIT=1 LELEKA_SM120_COMBINE_VEC4=1 LELEKA_SM120_DOWN_SUB16=1 LELEKA_SM120_HITS_IN_COMBINE=1; case $vb in RP|SP) export LELEKA_ORIGINAL_SERVE_EXPERT_PER_LAYER=yes;; *) export LELEKA_ORIGINAL_SERVE_EXPERT_PER_LAYER=no LELEKA_ORIGINAL_SERVE_PCIE_FRAC=0.65;; esac; case $vb in S*) export LELEKA_SERVE_PROFILE=1 STRATA_VERIFY_PROFILE=1;; *) export CUDA_INJECTION64_PATH=$DRT/tools/libleleka_cupti_trace.so LELEKA_CUPTI_TRIGGER=$D/cupti.trigger LCT_MAX_SECONDS=60 LD_LIBRARY_PATH=$DRT/cupti/lib:$LD_LIBRARY_PATH;; esac;;   # critical-path windows (plan 6b): RP = final profile set with the shipped placement (per-layer quota, share 0.45), RC = the hex-finish candidate (quota=no + PCIe 0.65), RD = its A/A twin; SP/SC = the same two placements with the step profile on and no CUPTI window (experts, pcie_experts, entries per window from the `DBG tier request` lines)
    TP|TC) export LELEKA_SM120_ATTN_DAILY=1 LELEKA_SM120_GU_SWIGLU=1 LELEKA_SM120_SIDE_MIXER=1 LELEKA_SM120_SIDE_QSA=1 LELEKA_SM120_SIDE_SHARED=1 LELEKA_SM120_FUSED_QSA_PRELUDE=1 LELEKA_DRAFT_FUSED_COMMIT=1 LELEKA_SM120_COMBINE_VEC4=1 LELEKA_SM120_DOWN_SUB16=1 LELEKA_SM120_HITS_IN_COMBINE=1; export LELEKA_POOL_TIMING=layers; case $vb in TP) export LELEKA_ORIGINAL_SERVE_EXPERT_PER_LAYER=yes;; *) export LELEKA_ORIGINAL_SERVE_EXPERT_PER_LAYER=no LELEKA_ORIGINAL_SERVE_PCIE_FRAC=0.65;; esac;;   # pool-layer trace (hex-finish, release 0ac612d2df74): the shipped placement (TP) and the candidate (TC), no CUPTI, no step profile; `leleka-serve pool-layer` lines in engine.log
    PS) export LELEKA_SM120_ATTN_DAILY=1 LELEKA_SM120_GU_SWIGLU=1 LELEKA_SM120_SIDE_MIXER=1 LELEKA_SM120_SIDE_QSA=1 LELEKA_SM120_SIDE_SHARED=1 LELEKA_SM120_FUSED_QSA_PRELUDE=1 LELEKA_DRAFT_FUSED_COMMIT=1 LELEKA_SM120_COMBINE_VEC4=1 LELEKA_SM120_DOWN_SUB16=1 LELEKA_SM120_HITS_IN_COMBINE=1 LELEKA_PROMPT_EMBED_ALIAS=1 LELEKA_ORIGINAL_SERVE_DECODE_RESERVE_MIB=130;;   # PG + the embedding alias and a decode reserve of 130 MiB: 12,384 expert slots instead of 12,192 (docs/experiments/vram-hit-share-gap.md, experiment 1; placement class)
    PW) export LELEKA_SM120_ATTN_DAILY=1 LELEKA_SM120_GU_SWIGLU=1 LELEKA_SM120_SIDE_MIXER=1 LELEKA_SM120_SIDE_QSA=1 LELEKA_SM120_SIDE_SHARED=1 LELEKA_SM120_FUSED_QSA_PRELUDE=1 LELEKA_DRAFT_FUSED_COMMIT=1 LELEKA_SM120_COMBINE_VEC4=1 LELEKA_SM120_DOWN_SUB16=1 LELEKA_SM120_HITS_IN_COMBINE=1 LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=2;;   # PG + a tier swap round every 2 verify rounds (vram-hit-share-gap.md, experiment 2; placement class)
    R) export LELEKA_REFILL_DEFER=on;;   # lever 5: the lent-slot refill queued inside the decode phase's assembly (same copies, other time)
    S) export LELEKA_ROUTE_TAIL_SKIP=7 LELEKA_ROUTE_TAIL_SKIP_MAX_CACHED=100;;
    T*) export LELEKA_ROUTE_TAIL_SKIP=7 LELEKA_ROUTE_TAIL_SKIP_MAX_CACHED=100; p=${vb#T}; p=${p%[a-z]}; [ "$p" != 45 ] && export LELEKA_ORIGINAL_SERVE_PCIE_FRAC=0.$p;;
    KA*) export LELEKA_ROUTE_TAIL_SKIP=7 LELEKA_ROUTE_TAIL_SKIP_MAX_CACHED=100 LELEKA_SM120_ATTN_DAILY=1 LELEKA_SM120_GU_SWIGLU=1;;
    KS*) export LELEKA_ROUTE_TAIL_SKIP=7 LELEKA_ROUTE_TAIL_SKIP_MAX_CACHED=100 LELEKA_SM120_SIDE_MIXER=1;;
    K*) export LELEKA_ROUTE_TAIL_SKIP=7 LELEKA_ROUTE_TAIL_SKIP_MAX_CACHED=100 LELEKA_SM120_ATTN_DAILY=1 LELEKA_SM120_GU_SWIGLU=1 LELEKA_SM120_SIDE_MIXER=1;;
    E) export LELEKA_ROUTE_TAIL_SKIP=7 LELEKA_ROUTE_TAIL_SKIP_MAX_CACHED=100;;
    *) echo "unknown variant $v"; continue;;
  esac
  export LELEKA_SPEC_STATS=1
  : >"$ST/logs/engine.log" 2>/dev/null
  nvidia-smi --query-gpu=timestamp,temperature.gpu,clocks.sm,clocks.mem,power.draw,utilization.gpu --format=csv -l 10 >"$D/mon.csv" 2>/dev/null & MON_PID=$!
  log "variant $v: leleka up --foreground (floor ${FLOOR:-profile})"
  t0=$(date +%s)
  # SPD_ARM_PROFILE=1 (release packages with the built-in profile that carries the switches): one profile per arm = the shipped profile without the guarded keys + this arm's exports
  if [ "${SPD_ARM_PROFILE:-0}" = 1 ]; then
    "$BIN/leleka" profiles show "${SPD_PROFILE_NAME:-rtx5090-32g}" | python3 -I "$SPD/tools/spd_arm_guard.py" make >"$D/profile.json" && UPX="$UPX --profile $D/profile.json" || { log "variant $v: arm profile failed"; continue; }
  fi
  setsid "$BIN/leleka" up --foreground $COMMON $UPX --timeout-s 1800 >"$D/up-foreground.txt" 2>&1 &
  SUP_PID=$!
  ready=0
  for _ in $(seq 1 700); do "$PFX/bin/leleka" status --state-dir "$ST" >/dev/null 2>&1 && { ready=1; break; }; kill -0 "$SUP_PID" 2>/dev/null || break; sleep 3; done
  [ $ready = 1 ] || { log "variant $v NOT READY"; tail -20 "$D/up-foreground.txt" | cut -c1-240; stop_stack; kill "$MON_PID" 2>/dev/null; continue; }
  log "ready after $(( $(date +%s) - t0 )) s"
  if [ -n "$FLOOR" ]; then "$PFX/bin/leleka" reconfigure --spec-min-p "$FLOOR" --state-dir "$ST" --assets "$AS" >"$D/reconfigure.txt" 2>&1; log "reconfigure --spec-min-p $FLOOR rc=$?"; fi
  "$PFX/bin/leleka" status --state-dir "$ST" --json >"$D/status.json" 2>&1
  # A/A guard (2026-11-11): the engine_env of a profile embedded in the binary OVERRIDES the shell env (pkg-s14+). Record what the engine really got and
  # refuse an arm whose switches differ from what it exports (SPD_AA_GUARD=0 disables). Details: spd_arm_guard.py
  grep -hE "requested Sm120Switches|expert cache [0-9]+ slots" "$ST/logs/engine.log" >"$D/effective-switches.txt" 2>/dev/null; grep -h "engine environment" "$D/up-foreground.txt" >>"$D/effective-switches.txt" 2>/dev/null
  if [ "${SPD_AA_GUARD:-1}" = 1 ] && ! python3 -I "$SPD/tools/spd_arm_guard.py" env "$D/up-foreground.txt" >"$D/aa-guard-env.txt" 2>&1; then
    log "variant $v NOT VALID (A/A guard): $(head -3 "$D/aa-guard-env.txt" | tr '\n' ' ')"; stop_stack; kill "$MON_PID" 2>/dev/null; continue
  fi
  args=(); for c in $CELLS; do args+=(--cell "$c"); done
  if [ "$vb" = S ]; then
    i=0
    for t in ${SPD_TUNES:-none 0.35 0.30 none 0.35 0.30}; do
      i=$((i + 1)); tj=""; [ "$t" != none ] && tj="{\"pcie_frac\":$t}"
      python3 -I "$SPD/tools/replay_hash.py" "${args[@]}" --url http://127.0.0.1:8081 --model qwen-iq3 --key-file "$ST/api-key" --out "$D/replay-$i-$t.jsonl" --max-requests "$MAXR" ${tj:+--tune "$tj"} >"$D/replay-$i.out" 2>&1
      log "pass $i tune=$t rc=$? $(wc -l <"$D/replay-$i-$t.jsonl") requests"
    done
    touch "$D/replay.jsonl"
  else
  case $vb in C|CL|CM|CN|CE|CT|CF|CU|CQ|CG|CV|CA|CY|CP|CS|CH|CD|CZ|WD|WH|WW|WZ|QP|QQ|QT|RP|RC|RD) cupti_arm=1;; *) cupti_arm=0;; esac
  if [ $cupti_arm = 1 ]; then spd_watch "$D/replay.jsonl" "$D/cupti.trigger" "$D" "${SPD_TRIG_LINES:-$TRIG_AT}" & WATCH_PID=$!; fi
  python3 -I "$SPD/tools/replay_hash.py" "${args[@]}" --url http://127.0.0.1:8081 --model qwen-iq3 --key-file "$ST/api-key" --out "$D/replay.jsonl" --max-requests "$MAXR" >"$D/replay.out" 2>&1
  log "replay rc=$? $(wc -l <"$D/replay.jsonl") requests"
  case $vb in C|CL|CM|CN|CE|CT|CF|CU|CQ|CG|CV|CA|CY|CP|CS|CH|CD|CZ|WD|WH|WW|WZ|QP|QQ|QT|RP|RC|RD) cupti_arm=1;; *) cupti_arm=0;; esac
  if [ $cupti_arm = 1 ]; then want_windows=$(echo ${SPD_TRIG_LINES:-$TRIG_AT} | wc -w); for _ in $(seq 1 90); do [ "$(ls "$D"/win-r*.done 2>/dev/null | wc -l)" -ge "$want_windows" ] && break; sleep 1; done; kill "$WATCH_PID" 2>/dev/null; fi
  fi
  cp "$ST/logs/engine.log" "$D/engine.log" 2>/dev/null; cp "$ST/logs/requests.log" "$D/requests.log" 2>/dev/null
  # the switch line of the engine log appears with the first request: check it after the arm ran and mark the arm, never abort it
  if [ "${SPD_AA_GUARD:-1}" = 1 ]; then python3 -I "$SPD/tools/spd_arm_guard.py" check "$D/engine.log" "$D/up-foreground.txt" >"$D/aa-guard.txt" 2>&1 || log "variant $v INVALID (A/A guard): $(head -3 "$D/aa-guard.txt" | tr '\n' ' ')"; fi
  stop_stack; kill "$MON_PID" 2>/dev/null; MON_PID=
  sleep 5
done
log "done"
