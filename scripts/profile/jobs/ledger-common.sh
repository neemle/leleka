# Sourced by the 90x-ledger-*.sh holder jobs (copied next to them on the server, ~/work/ledger/).
# Runs the PORT (test binary) or the unmodified ORIGINAL (strata) with the CUPTI tracer injected and a trigger-file window.
set -uo pipefail
export PATH=$HOME/cuda-toolkits/13.2.2/bin:$PATH RUST_BACKTRACE=1
export LD_LIBRARY_PATH=$HOME/cuda-toolkits/cublas-12.9.1.4/lib:$HOME/cuda-toolkits/13.2.2/lib64:${LD_LIBRARY_PATH:-}
A=/home/para/work/leleka/models/leleka-gates/assets
G=$HOME/work/gpu-runs
LD=$HOME/work/ledger
OUT=$LD/traces; mkdir -p $OUT
CUPTI_LIB=$HOME/work/cupti-trace/libleleka_cupti_trace.so
TRIG=$LD/cupti.trigger
ORIG=${ORIG:-$HOME/work/numerics-orig/build/strata}
PROFILE=$G/baseline/profile.bin
T_LONG=backend::original_serve_smoke::original_serve_long_context_streamed_kv_smoke
T_CORPUS=original_serve_smoke_prompt_decode
mkdir -p $G/mtp-staging-own; chmod 700 $G/mtp-staging-own
export LELEKA_STRA169_KAR_PROVENANCE=$A/qwen-iq3-s-l2-v4.kar.provenance.json
export LELEKA_STRA169_IQ3S_SHARD0=$A/model/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
export LELEKA_STRA169_IQ3S_SHARD1=$A/model/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf
export LELEKA_STRA169_MTP_PACK=$A/data/mtp-rt LELEKA_STRA169_MTP_STAGING=$G/mtp-staging-own
export LELEKA_ORIGINAL_SERVE_BUDGET_GIB=30 LELEKA_BRINGUP_TRACE=1 LELEKA_SERVE_PROFILE=1
PORT_TIER="LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS=2048 LELEKA_ORIGINAL_SERVE_EXPERT_PER_LAYER=yes LELEKA_ORIGINAL_SERVE_EXPERT_PROFILE=$PROFILE LELEKA_ORIGINAL_SERVE_PCIE_FRAC=0.55"
BIN=${BIN:-$LD/bin/rt-base}

mem_ok() { local avail; avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); echo "MemAvailable GiB: $avail"; [ "${avail:-0}" -ge "$1" ]; }

# trig LABEL SECONDS OUTNAME: ask the injected tracer for one window (same protocol as the daemon's trigger file)
trig() {
  rm -f $TRIG.active $TRIG.done $TRIG.stop
  printf '{"seconds": %s, "out": "%s/%s", "label": "%s"}\n' "$2" "$OUT" "$3" "$1" > $TRIG.tmp && mv $TRIG.tmp $TRIG
  for _ in $(seq 100); do [ -e $TRIG.active ] && return 0; sleep 0.05; done
  echo "TRIGGER-NOT-TAKEN $1"
}
trig_stop() { touch $TRIG.stop; }
stamp() { perl -MTime::HiRes=time -ne 'BEGIN{$|=1} printf "%.3f %s", time, $_'; }
header() { date -u +%FT%TZ; uname -r; nvidia-smi --query-gpu=name,driver_version,clocks.max.sm --format=csv,noheader; sha256sum $BIN $CUPTI_LIB; }

# port_long LABEL TOKENS REPEAT TRIG_LINE_REGEX TRIG_AFTER_N WINDOW_S [ENV=V ...]
# one model process of the port's long-context smoke (chunk 8192, INT8 KV streamed, 16 new tokens); the tracer window starts
# when the TRIG_AFTER_N-th line matching TRIG_LINE_REGEX has been printed. TRIG_AFTER_N=0: no window (tracer not injected).
port_long() {
  local label=$1 toks=$2 rep=$3 re=$4 after=$5 win=$6; shift 6
  local inj=()
  [ "$after" -gt 0 ] && inj=(CUDA_INJECTION64_PATH=$CUPTI_LIB LELEKA_CUPTI_TRIGGER=$TRIG LCT_MAX_SECONDS=400)
  echo "=== port $label tokens=$toks repeat=$rep trigger=$re#$after win=${win}s: $*"; date -u +%FT%TZ
  rm -f $TRIG $TRIG.active $TRIG.done
  mkdir -p $G/ledger-ids
  local n=0
  env "${inj[@]}" LELEKA_ORIGINAL_SERVE_LONG_SMOKE=yes LELEKA_ORIGINAL_SERVE_LONG_TOKENS=$toks LELEKA_ORIGINAL_SERVE_LONG_REPEAT=$rep \
    LELEKA_ORIGINAL_SERVE_LONG_MAX_NEW=16 LELEKA_ORIGINAL_SERVE_MAX_CONTEXT=262144 LELEKA_ORIGINAL_SERVE_CAPACITY=8192 \
    LELEKA_ORIGINAL_SERVE_KV_RESIDENT=20480 "$@" \
    $BIN --ignored --exact --test-threads=1 --nocapture $T_LONG 2>&1 | stamp | tee $OUT/$label.full | while IFS= read -r line; do
      case "$line" in *"$re"*) n=$((n+1)); [ "$after" -gt 0 ] && [ $n -eq "$after" ] && trig "$label" "$win" "$label";; esac
      case "$line" in *PREFILL-PROFILE*|*PREFILL-R*|*long-smoke*|*"test result"*|*panicked*|*"[lct]"*|*TRIGGER*) printf '%s\n' "${line:0:420}";; esac
    done
  echo "rc=${PIPESTATUS[0]} port=$label"; date -u +%FT%TZ
}

# port_corpus LABEL TRIG_AFTER_N WINDOW_S [ENV=V ...]: the 6 prompts of prompts.txt, each served twice, 128 new tokens, static residency;
# the window starts after the N-th "DBG profile request" line (a finished request).
port_corpus() {
  local label=$1 after=$2 win=$3; shift 3
  local inj=()
  [ "$after" -gt 0 ] && inj=(CUDA_INJECTION64_PATH=$CUPTI_LIB LELEKA_CUPTI_TRIGGER=$TRIG LCT_MAX_SECONDS=400)
  echo "=== port $label corpus trigger=after request #$after win=${win}s: $*"; date -u +%FT%TZ
  rm -f $TRIG $TRIG.active $TRIG.done
  local n=0
  env "${inj[@]}" LELEKA_ORIGINAL_SERVE_SMOKE=yes LELEKA_SMOKE_PROMPTS=$G/prompts.txt LELEKA_SMOKE_MAX_NEW=128 LELEKA_SMOKE_MIN_P=0.5 LELEKA_SMOKE_REPEAT=2 \
    LELEKA_ORIGINAL_SERVE_MAX_CONTEXT=4096 LELEKA_ORIGINAL_SERVE_CAPACITY=2048 LELEKA_SMOKE_PROMPT_CACHE=0 LELEKA_GRAPH_EXEC_REUSE=off \
    LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=0 $PORT_TIER "$@" \
    $BIN --ignored --test-threads=1 --nocapture $T_CORPUS 2>&1 | stamp | tee $OUT/$label.full | while IFS= read -r line; do
      case "$line" in *"DBG profile request"*) n=$((n+1)); [ "$after" -gt 0 ] && [ $n -eq "$after" ] && trig "$label" "$win" "$label";; esac
      case "$line" in *"DBG profile request"*|*"DBG timing"*|*"DBG tier request"*|*"smoke:"*|*"test result"*|*panicked*|*"[lct]"*|*TRIGGER*) printf '%s\n' "${line:0:420}";; esac
    done
  echo "rc=${PIPESTATUS[0]} port=$label"; date -u +%FT%TZ
}

# orig_serve LABEL LELEKA_FLAGS... -- REQUEST_FILE_LINES... : the unmodified Original in --serve mode; requests are fed through a FIFO
# one at a time; before request number TRIG_BEFORE a tracer window of WINDOW_S seconds is requested (TRIG_BEFORE=0: none).
# usage: orig_serve LABEL TRIG_BEFORE WINDOW_S "flags" reqfile
orig_serve() {
  local label=$1 before=$2 win=$3 flags=$4 req=$5
  local inj=()
  [ "$before" -gt 0 ] && inj=(CUDA_INJECTION64_PATH=$CUPTI_LIB LELEKA_CUPTI_TRIGGER=$TRIG LCT_MAX_SECONDS=400)
  echo "=== original $label trigger before request #$before win=${win}s: $flags"; date -u +%FT%TZ
  rm -f $TRIG $TRIG.active $TRIG.done
  local d=$OUT/$label.orig; mkdir -p $d; rm -f $d/fifo; mkfifo $d/fifo
  local kar=${KAR_PATH:-/proc/self/fd/${LELEKA_STRA169_KAR_FD:-0}}
  env "${inj[@]}" LELEKA_DECODE_TIMING=1 $ORIG --pack $A/data/iq3_s --native $A/model/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
    --ple-gguf $A/model/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf --ple-kar $kar --ple-kar-level 2 \
    --serve --mtp $A/data/mtp-rt --kv int8 $flags \
    < $d/fifo > $d/out.txt 2> $d/err.txt &
  local pid=$!
  exec 7>$d/fifo
  for _ in $(seq 1200); do grep -q "^READY" $d/out.txt 2>/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 0.5; done
  grep -q "^READY" $d/out.txt || { echo "original did not become ready"; tail -3 $d/err.txt | cut -c1-300; exec 7>&-; kill $pid 2>/dev/null; return 1; }
  local i=0 line
  while IFS= read -r line; do
    i=$((i+1))
    [ "$line" = QUIT ] && break
    [ "$before" -gt 0 ] && [ $i -eq "$before" ] && trig "$label" "$win" "$label"
    echo "$(date +%s.%N) request $i sent"
    printf '%s\n' "$line" >&7
    for _ in $(seq 6000); do [ "$(grep -c '^DONE' $d/out.txt)" -ge $i ] && break; kill -0 $pid 2>/dev/null || break; sleep 0.2; done
    echo "$(date +%s.%N) request $i done: $(grep '^DONE' $d/out.txt | sed -n ${i}p | cut -c1-120)"
  done < $req
  echo QUIT >&7; exec 7>&-
  wait $pid; echo "rc=$? original=$label"; date -u +%FT%TZ
  grep -E "prefill [0-9]+ tokens|PCIe probe" $d/err.txt | cut -c1-300
  grep -E "strata decode|strata serve: (prompt|decode)" $d/err.txt | cut -c1-600 | head -40
  grep "^DONE" $d/out.txt | awk '{printf "ORIG-DONE produced %s prompt_ms %s decode_ms %s -> %.2f tok/s\n", $2, $4, $5, $2*1000/$5}'
}
