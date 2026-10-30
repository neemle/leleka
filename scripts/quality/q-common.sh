# Sourced by the 99x-quality-*.sh holder jobs (docs/quality-gate.md). Defines orig_run (the unmodified Original,
# teacher-forced reads + free requests) and port_run (the port's Original-serve smoke, forced pass + free pass).
# Layout: $Q = ~/work/gpu-runs/quality (cases/, force/, runs/<label>/); scripts are copied there by the operator.
export LD_LIBRARY_PATH=$HOME/cuda-toolkits/cublas-12.9.1.4/lib:$HOME/cuda-toolkits/13.2.2/lib64:${LD_LIBRARY_PATH:-}
A=/home/para/work/leleka/models/leleka-gates/assets
G=$HOME/work/gpu-runs
Q=$G/quality
PH=$G/baseline/profile.bin
ORIG_BIN=${ORIG_BIN:-/home/para/work/leleka/models/leleka-gates/stra169-ladder/build-sm120/strata}
ALL17=O0,O1,O2,O3,O4,O5,Ob0,Ob3,Ob4,S0,S2,S3,A0,A2,A3,A4,A5
mkdir -p $G/mtp-staging-own; chmod 700 $G/mtp-staging-own $Q/runs 2>/dev/null; mkdir -p $Q/runs
mem_ok() { local avail; avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); echo "MemAvailable GiB: $avail"; [ "$avail" -ge ${1:-60} ]; }
header() { date -u +%FT%TZ; uname -r; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; }

# orig_run LABEL READS FREE FREEKEYS ORIGINAL-FLAGS...
#   READS: comma list of case names (q_mkreqs.py SPEC); FREE: number of free 128-token requests; FREEKEYS: request keys for them.
#   Flags: everything after the four arguments is appended to the common Original flags (put --ple-kar/--ple-kar-level
#   choices and the expert tier there). STRATA_LOGPOS rows land in runs/LABEL/logpos (top-16 per row).
orig_run() {
  local label=$1 reads=$2 free=$3 keys=$4; shift 4
  local d=$Q/runs/$label; rm -rf $d; mkdir -p $d
  python3 $Q/q_mkreqs.py $Q/cases $d/reqs.txt --read "$reads" --free $free --free-keys "$keys" > /dev/null || return 1
  echo "=== original $label: $* | reads=$reads free=$free keys=$keys bin=$(basename $(dirname $(dirname $ORIG_BIN)))/$(basename $(dirname $ORIG_BIN))"; date -u +%FT%TZ
  STRATA_LOGPOS=$d/logpos STRATA_LOGPOS_TOPK=16 $ORIG_BIN \
    --pack $A/data/iq3_s --native $A/model/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
    --ple-gguf $A/model/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf \
    --serve --mtp $A/data/mtp-rt --kv int8 --spec 4 --suffix-draft 3 --spec-min-p 0.5 --expert-profile $PH --pcie-frac 0.55 \
    "$@" < $d/reqs.txt > $d/out.txt 2> $d/err.txt
  echo "rc=$? original=$label"; date -u +%FT%TZ
  echo "requests: $(grep -c '^DONE' $d/out.txt) done, $(grep -c '^ERR' $d/out.txt) errors, logpos rows $(wc -l < $d/logpos 2>/dev/null)"
  grep -m3 '^ERR' $d/out.txt
  grep -E "strata serve: (decode expert cache|prompt)" $d/err.txt | tail -3 | cut -c1-200
}
# the Original's KAR PLE level 2 through the holder's sealed memfd (no second page cache of the 52 GB file)
kar_args() { echo "--ple-kar ${KAR_PATH:-/proc/self/fd/${LELEKA_STRA169_KAR_FD:-0}} --ple-kar-level 2"; }

# port_run LABEL [ENV=V ...]: the port's smoke corpus (6 prompts, 2 passes): pass 0 is teacher-forced along the Original's
# pass-0 tokens ($Q/force/c<i>.truth), pass 1 is free; every window's top-16 logprobs are traced.
BIN=${BIN:-$HOME/work/leleka-quality-bin/q-4}
port_env() {
  export LELEKA_STRA169_KAR_PROVENANCE=$A/qwen-iq3-s-l2-v4.kar.provenance.json
  export LELEKA_STRA169_IQ3S_SHARD0=$A/model/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
  export LELEKA_STRA169_IQ3S_SHARD1=$A/model/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf
  export LELEKA_STRA169_MTP_PACK=$A/data/mtp-rt LELEKA_STRA169_MTP_STAGING=$G/mtp-staging-own LELEKA_ORIGINAL_SERVE_BUDGET_GIB=30
  export LELEKA_SMOKE_PROMPT_CACHE=0 LELEKA_GRAPH_EXEC_REUSE=off LELEKA_BRINGUP_TRACE=1 LELEKA_TRACE_LOGPROBS=16
}
PORT_TIER="LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS=2048 LELEKA_ORIGINAL_SERVE_EXPERT_PER_LAYER=yes LELEKA_ORIGINAL_SERVE_PCIE_FRAC=0.55 LELEKA_ORIGINAL_SERVE_EXPERT_PROFILE=$PH"
port_run() {
  local label=$1; shift
  local d=$Q/runs/$label; rm -rf $d; mkdir -p $d
  port_env
  echo "=== port $label: $*"; date -u +%FT%TZ
  env LELEKA_ORIGINAL_SERVE_SMOKE=yes LELEKA_SMOKE_PROMPTS=$G/prompts.txt LELEKA_SMOKE_MAX_NEW=128 LELEKA_SMOKE_MIN_P=0.5 LELEKA_SMOKE_REPEAT=2 \
    LELEKA_SMOKE_FORCE_DIR=$Q/force LELEKA_SMOKE_FORCE_PASSES=1 "$@" \
    $BIN --ignored --test-threads=1 --nocapture original_serve_smoke_prompt_decode 2>&1 \
    | grep -a -E '^[0-9]+	|^DBG (corpus|logprobs|forced|timing|smoke)|smoke: (greedy|sampled|short)|expert cache|test result|panicked|FAILED' > $d/port.log
  echo "rc=${PIPESTATUS[0]} port=$label"; date -u +%FT%TZ
  grep -a -E 'DBG corpus [0-9]+ pass=[0-9]+ forced:|test result|panicked' $d/port.log | cut -c1-200
}

# port_long LABEL [ENV=V ...]: the port's long-context smoke on the 16,000-token prompt (prefill-708/prompt16000.ids is its own prompt),
# 4 generated tokens, windows traced (top-16 per row). LELEKA_ORIGINAL_SERVE_CAPACITY selects the prefill chunk.
port_long() {
  local label=$1; shift
  local d=$Q/runs/$label; rm -rf $d; mkdir -p $d
  port_env
  echo "=== port-long $label: $*"; date -u +%FT%TZ
  env LELEKA_ORIGINAL_SERVE_LONG_SMOKE=yes LELEKA_ORIGINAL_SERVE_LONG_TOKENS=16000 LELEKA_ORIGINAL_SERVE_LONG_MAX_NEW=4 \
    LELEKA_ORIGINAL_SERVE_KV_RESIDENT=20480 LELEKA_ORIGINAL_SERVE_MAX_CONTEXT=20480 "$@" \
    $BIN --ignored --test-threads=1 --nocapture original_serve_long_context_streamed_kv_smoke 2>&1 \
    | grep -a -E '^[0-9]+	|^DBG logprobs|long-smoke|test result|panicked|FAILED' > $d/port.log
  echo "rc=${PIPESTATUS[0]} port-long=$label"; date -u +%FT%TZ
  grep -a -E 'long-smoke (prefill|output ids)|test result|panicked' $d/port.log | cut -c1-200
}

# orig_serve LABEL REQFILE ORIGINAL-FLAGS...: like orig_run with a ready request file (runs/LABEL/reqs.txt); same common flags.
orig_serve() {
  local label=$1 reqs=$2; shift 2
  local d=$Q/runs/$label; rm -rf $d; mkdir -p $d; cp $reqs $d/reqs.txt
  echo "=== original $label: $*"; date -u +%FT%TZ
  STRATA_LOGPOS=$d/logpos STRATA_LOGPOS_TOPK=16 $ORIG_BIN \
    --pack $A/data/iq3_s --native $A/model/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
    --ple-gguf $A/model/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf \
    --serve --mtp $A/data/mtp-rt --kv int8 --spec 4 --suffix-draft 3 --spec-min-p 0.5 --expert-profile $PH --pcie-frac 0.55 \
    "$@" < $d/reqs.txt > $d/out.txt 2> $d/err.txt
  echo "rc=$? original=$label"; date -u +%FT%TZ
  grep -E "^DONE|^ERR" $d/out.txt | cut -c1-200
  grep -E "strata serve: prompt" $d/err.txt | tail -3 | cut -c1-220
}
