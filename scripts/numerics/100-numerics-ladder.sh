set -uo pipefail
export RUST_BACKTRACE=1 LD_LIBRARY_PATH=$HOME/cuda-toolkits/cublas-12.9.1.4/lib:$HOME/cuda-toolkits/13.2.2/lib64:${LD_LIBRARY_PATH:-}
A=/home/para/work/leleka/models/leleka-gates/assets
N=$HOME/work/gpu-runs/numerics
mkdir -p $HOME/work/gpu-runs/mtp-staging-own; chmod 700 $HOME/work/gpu-runs/mtp-staging-own
rm -rf $N/resid_lad; mkdir -p $N/resid_lad
export LELEKA_ORIGINAL_SERVE_SMOKE=yes LELEKA_SMOKE_PROMPTS=$N/prompts_lad.txt LELEKA_SMOKE_MAX_NEW=40 LELEKA_SMOKE_MIN_P=0.0 LELEKA_TRACE_LOGPROBS=8 LELEKA_TRACE_DRIVER_ERRORS=1
export LELEKA_TRACE_RESIDUAL=$N/resid_lad LELEKA_TRACE_PLE=1 LELEKA_TRACE_LADDER=1
export LELEKA_STRA169_KAR_PROVENANCE=$A/qwen-iq3-s-l2-v4.kar.provenance.json
export LELEKA_STRA169_IQ3S_SHARD0=$A/model/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
export LELEKA_STRA169_IQ3S_SHARD1=$A/model/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf
export LELEKA_STRA169_MTP_PACK=$A/data/mtp-rt LELEKA_STRA169_MTP_STAGING=$HOME/work/gpu-runs/mtp-staging-own
export LELEKA_ORIGINAL_SERVE_BUDGET_GIB=24
cd ~/work/leleka-numerics
date -u +%FT%TZ
$HOME/work/numerics-bin/leleka_runtime_test --ignored --test-threads=1 --nocapture original_serve_smoke 2>&1
echo "rc=$?"
date -u +%FT%TZ
