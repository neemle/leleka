# sourced by the 91x-mem-*.sh job scripts (claude/memory-safety). Model inputs as the prefix jobs; experts are FILE-MAPPED by default so
# MemAvailable stays high (the operator's rule: >= 15 GiB at all times); a watchdog kills the test if it ever falls below 15 GiB.
export PATH=$HOME/cuda-toolkits/13.2.2/bin:$PATH RUST_BACKTRACE=1 LD_LIBRARY_PATH=$HOME/cuda-toolkits/cublas-12.9.1.4/lib:$HOME/cuda-toolkits/13.2.2/lib64:${LD_LIBRARY_PATH:-}
A=/home/para/work/leleka/models/leleka-gates/assets
G=$HOME/work/gpu-runs
mkdir -p $G/mtp-staging-own $G/mem-logs; chmod 700 $G/mtp-staging-own
export LELEKA_STRA169_KAR_PROVENANCE=$A/qwen-iq3-s-l2-v4.kar.provenance.json
export LELEKA_STRA169_IQ3S_SHARD0=$A/model/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
export LELEKA_STRA169_IQ3S_SHARD1=$A/model/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf
export LELEKA_STRA169_MTP_PACK=$A/data/mtp-rt LELEKA_STRA169_MTP_STAGING=$G/mtp-staging-own LELEKA_ORIGINAL_SERVE_BUDGET_GIB=30
export LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS=2048 LELEKA_ORIGINAL_SERVE_EXPERT_PER_LAYER=yes LELEKA_ORIGINAL_SERVE_EXPERT_PROFILE=$G/baseline/profile.bin LELEKA_ORIGINAL_SERVE_PCIE_FRAC=0.55
export LELEKA_ORIGINAL_SERVE_SEED=off LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=0
export LELEKA_ORIGINAL_SERVE_CAPACITY=${LELEKA_ORIGINAL_SERVE_CAPACITY:-8192} LELEKA_ORIGINAL_SERVE_KV_RESIDENT=20480 LELEKA_ORIGINAL_SERVE_MAX_CONTEXT=262144
export LELEKA_MEM_SMOKE=yes LELEKA_SERVE_PROFILE=1
BIN=${BIN:-$HOME/work/leleka-mem-bin/mem-a8}
RAWDIR=$G/mem-logs
avail_gib() { awk '/MemAvailable/{printf "%d", $2/1048576}' /proc/meminfo; }
swap_used_mib() { awk '/SwapTotal/{t=$2} /SwapFree/{f=$2} END{printf "%d", (t-f)/1024}' /proc/meminfo; }
holder_state() { echo "host: MemAvailable $(avail_gib) GiB, swap used $(swap_used_mib) MiB, Shmem $(awk '/^Shmem:/{printf "%d", $2/1048576}' /proc/meminfo) GiB, psi $(head -1 /proc/pressure/memory)"; }
preflight() {
  local need=${1:-45} a; a=$(avail_gib)
  date -u +%FT%TZ; uname -r; nvidia-smi --query-gpu=name,driver_version,memory.used,memory.total --format=csv,noheader; holder_state
  sha256sum $BIN | cut -c1-24
  if [ "$a" -lt "$need" ]; then echo "ABORT preflight: MemAvailable ${a} GiB < ${need} GiB needed to start"; exit 3; fi
  if [ -n "${LELEKA_STRA169_KAR_FD:-}" ] && [ ! -e /proc/self/fd/$LELEKA_STRA169_KAR_FD ]; then echo "ABORT preflight: no inherited KAR fd"; exit 3; fi
  ulimit -l; grep -i "locked memory" /proc/self/limits
}
# watchdog: below 15 GiB MemAvailable the test process is stopped (SIGTERM, then SIGKILL)
watch_start() {
  ( while sleep 2; do a=$(avail_gib); if [ "$a" -lt "${WATCH_MIN_GIB:-15}" ]; then echo "WATCHDOG: MemAvailable ${a} GiB < ${WATCH_MIN_GIB:-15} GiB: stopping $BIN"; pkill -TERM -f "$BIN"; sleep 15; pkill -KILL -f "$BIN"; fi; done ) &
  WATCH=$!
  ( while sleep 30; do echo "MEMW $(date -u +%T) avail_gib=$(avail_gib) swap_used_mib=$(swap_used_mib) $(head -1 /proc/pressure/memory)"; done ) &
  SAMPLER=$!
}
watch_stop() { kill $WATCH $SAMPLER 2>/dev/null; }
# run_mem LABEL TEST [ENV=V ...]: one process = one model load + one scenario; raw output kept outside git, the filtered view goes to the job log
run_mem() {
  local label=$1 test=$2; shift 2
  local raw=$RAWDIR/$label.$(date -u +%m%dT%H%M%S).log
  echo "=== mem $label ($test): $*"; date -u +%FT%TZ; echo "raw: $raw"
  env "$@" nice -n 15 $BIN --ignored --exact --test-threads=1 --nocapture $test 2>&1 | tee $raw | cut -c1-3000 | awk '
    /^MEM-(TABLE|LEDGER)/ {p=1; print; next}
    /^MEM-|^leleka-memory|^PROBE|^leleka-serve (kv|expert|prefix cache on|conversation)|^DBG timing|test result|panicked|FAILED|^ABORT|^WATCHDOG|^thread / {p=0; print; next}
    p {print}'
  echo "rc=${PIPESTATUS[0]} label=$label"; date -u +%FT%TZ; holder_state
}
