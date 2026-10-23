#!/usr/bin/env bash
# mem-laptop-run.sh LABEL BIN [ENV=V ...]: one process of the memory smoke on the laptop GPU (laptop profile: mapped experts, read-only KAR file)
set -uo pipefail
label=$1; bin=$2; shift 2
export LD_LIBRARY_PATH=$(ls -d $HOME/cublas-12.9.1.4/x/*/lib | head -1):${LD_LIBRARY_PATH:-}
export PATH=$HOME/cuda-toolkits/13.2.2/bin:$PATH
M=$HOME/laptop/model
mkdir -p -m 700 $HOME/laptop/mtp-staging
export LELEKA_MEM_SMOKE=yes LELEKA_SERVE_PROFILE=1
export LELEKA_STRA169_IQ3S_SHARD0=$M/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf LELEKA_STRA169_IQ3S_SHARD1=$M/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf
export LELEKA_MEM_KAR_FILE=$M/qwen-iq3-s-l2-v4.kar LELEKA_STRA169_KAR_PROVENANCE=$M/qwen-iq3-s-l2-v4.kar.provenance.json
export LELEKA_STRA169_MTP_PACK=$HOME/laptop/data/mtp-rt LELEKA_STRA169_MTP_STAGING=$HOME/laptop/mtp-staging
export LELEKA_ORIGINAL_SERVE_EXPERT_PROFILE=$HOME/laptop/data/expert-profile.bin LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS=auto
export LELEKA_ORIGINAL_SERVE_SEED=off LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=0
export LELEKA_ORIGINAL_SERVE_BUDGET_GIB=15 LELEKA_ORIGINAL_SERVE_CAPACITY=2048 LELEKA_LAPTOP_CPU_WORKERS=7
export LELEKA_ORIGINAL_SERVE_MAX_CONTEXT=${LELEKA_ORIGINAL_SERVE_MAX_CONTEXT:-32768} LELEKA_ORIGINAL_SERVE_KV_RESIDENT=${LELEKA_ORIGINAL_SERVE_KV_RESIDENT:-20480}
export LELEKA_MEM_ABORT_GIB=${LELEKA_MEM_ABORT_GIB:-8} LELEKA_MEM_EXPERTS=mapped
for kv in "$@"; do export "$kv"; done
until mkdir ~/LAPTOP_GPU.lock 2>/dev/null; do sleep 30; done
echo "claude/memory-safety $label $(date -u +%FT%TZ)" > ~/LAPTOP_GPU.lock/owner
trap 'rm -rf ~/LAPTOP_GPU.lock' EXIT
date -u +%FT%TZ; sha256sum $bin | cut -c1-24; free -m | head -2
mkdir -p /mnt/c/Users/pavel/work/mem-logs
# watchdog: stop the test below the floor
( while sleep 2; do a=$(awk '/MemAvailable/{printf "%d", $2/1048576}' /proc/meminfo); if [ "$a" -lt ${LELEKA_MEM_ABORT_GIB} ]; then echo "WATCHDOG: MemAvailable ${a} GiB"; pkill -TERM -f "$bin"; sleep 10; pkill -KILL -f "$bin"; fi; done ) &
W=$!
$bin --ignored --exact --test-threads=1 --nocapture backend::original_serve_memory_smoke::original_serve_memory_smoke 2>&1 | tee /mnt/c/Users/pavel/work/mem-logs/$label.full | awk '
    /^MEM-(TABLE|LEDGER)/ {p=1; print; next}
    /^MEM-|^leleka-memory|^leleka-serve (kv|expert|prefix cache on|conversation)|test result|panicked|FAILED|^ABORT|^WATCHDOG|^thread / {p=0; print; next}
    p {print}' | cut -c1-2400
echo "rc=${PIPESTATUS[0]} label=$label"; kill $W 2>/dev/null; date -u +%FT%TZ; free -m | head -2
