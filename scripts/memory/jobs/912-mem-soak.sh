set -uo pipefail
# claude/memory-safety: 220 mixed requests (cancels, over-long refusals, 100k/180k prompts, prefix churn under a 2 GiB cache); RSS/swap/pinned/VRAM/fds/threads flat after warm-up
source ~/work/mem-jobs/mem-common.sh
cd $HOME/work/leleka-mem-bin
preflight 45
watch_start
run_mem soak backend::original_serve_memory_smoke::original_serve_memory_smoke LELEKA_MEM_SCENARIO=soak LELEKA_MEM_REQUESTS=220 LELEKA_MEM_PREFIX_MIB=2048 LELEKA_MEM_BIG=100000,180000 LELEKA_MEM_BIG_EVERY=55 LELEKA_MEM_SESSIONS=6 LELEKA_MEM_WARMUP=40
watch_stop
holder_state
