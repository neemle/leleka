# claude/perf3 task 3: model-free exactness + timing probe of the hyper-connection down projection variants (R rows per warp) against the Original's staged kernel. Not a model process.
set -uo pipefail
export LD_LIBRARY_PATH=$HOME/cuda-toolkits/13.2.2/lib64:${LD_LIBRARY_PATH:-}
nvidia-smi --query-gpu=name,driver_version,clocks.sm,pstate --format=csv,noheader
cd ${CHAIN_DIR:-$HOME/work/leleka-perf3/chain3} && sha256sum chain_probe ptx/chain_window.ptx | cut -c1-16
./chain_probe $PWD/ptx gr | grep -E "RESULT gr_down|RESULT gr_time|MISMATCH|summary"
echo "rc=${PIPESTATUS[0]}"
nvidia-smi --query-gpu=clocks.sm,pstate,power.draw --format=csv,noheader
