# Sourced by the p3*-*.sh holder jobs of claude/perf3 (copied next to them as ~/work/leleka-perf3/common.sh).
# Environment of the long-context smoke of jobs 968/973 (tier 2048 slots per layer + profile, INT8 KV streamed, 30 GiB budget) + helpers.
set -uo pipefail
export PATH=$HOME/cuda-toolkits/13.2.2/bin:$PATH RUST_BACKTRACE=1 LD_LIBRARY_PATH=$HOME/cuda-toolkits/cublas-12.9.1.4/lib:$HOME/cuda-toolkits/13.2.2/lib64:${LD_LIBRARY_PATH:-}
A=/home/para/work/leleka/models/leleka-gates/assets
G=$HOME/work/gpu-runs
P3=$HOME/work/leleka-perf3
mkdir -p $G/mtp-staging-own; chmod 700 $G/mtp-staging-own
export LELEKA_ORIGINAL_SERVE_LONG_SMOKE=yes LELEKA_ORIGINAL_SERVE_LONG_MAX_NEW=16
export LELEKA_ORIGINAL_SERVE_MAX_CONTEXT=262144 LELEKA_ORIGINAL_SERVE_CAPACITY=8192 LELEKA_ORIGINAL_SERVE_KV_RESIDENT=20480
export LELEKA_STRA169_KAR_PROVENANCE=$A/qwen-iq3-s-l2-v4.kar.provenance.json
export LELEKA_STRA169_IQ3S_SHARD0=$A/model/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
export LELEKA_STRA169_IQ3S_SHARD1=$A/model/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf
export LELEKA_STRA169_MTP_PACK=$A/data/mtp-rt LELEKA_STRA169_MTP_STAGING=$G/mtp-staging-own
export LELEKA_ORIGINAL_SERVE_BUDGET_GIB=30 LELEKA_BRINGUP_TRACE=1
TIER="LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS=2048 LELEKA_ORIGINAL_SERVE_EXPERT_PER_LAYER=yes LELEKA_ORIGINAL_SERVE_EXPERT_PROFILE=$G/baseline/profile.bin LELEKA_ORIGINAL_SERVE_PCIE_FRAC=0.55"
T=backend::original_serve_smoke::original_serve_long_context_streamed_kv_smoke
avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
echo "MemAvailable GiB: $avail"; date -u +%FT%TZ
if [ "$avail" -lt 30 ]; then echo "abort: MemAvailable < 30 GiB"; exit 3; fi
cd $P3
BIN=${BIN:-$P3/bin/rt-a2}
sha256sum $BIN | cut -c1-16; nvidia-smi --query-gpu=name,driver_version,memory.used --format=csv,noheader
# run LABEL VAR=val ...  one model process (the holder's inherited KAR fd), env as given; the long smoke
run() { date -u +%FT%TZ; echo "=== $1"; shift; env "$@" nice -n 5 $BIN --ignored --exact --test-threads=1 --nocapture $T 2>&1 | grep -E "^long-smoke|PREFILL-PROFILE|PREFILL-R|PREFILL-COMMANDS|DBG vram|leleka-serve expert cache|test result|panicked|FAILED|thread '"| cut -c1-${CUT:-1800}; echo "rc=${PIPESTATUS[0]}"; date -u +%FT%TZ; }
