set -uo pipefail
# claude/memory-safety: RSS slope / leak question (arm: default). Mixed requests for 11000 s (8k..180k prompts, shared and unshared sessions, prefix-cache churn under an auto budget,
# cancels, over-long refusals), sampled every 30 s: RSS anon/file/shmem, swap, meminfo, VRAM, prefix store, glibc heap; OLS + Theil-Sen slope per 1000 requests after a 25% warm-up.
# File-mapped experts (MemAvailable stays ~58 GiB; the 15 GiB rule): an anon/shmem leak shows the same as with the resident bank.
source ~/work/mem-jobs/mem-common.sh
cd $HOME/work/leleka-mem-bin
preflight 45
watch_start
run_mem leak-919-check backend::original_serve_memory_smoke::original_serve_memory_smoke  LELEKA_MEM_SCENARIO=leak LELEKA_MEM_LEAK_SECS=420 LELEKA_MEM_LEAK_SAMPLE_S=10 LELEKA_MEM_BIG_EVERY=1000 LELEKA_MEM_PREFIX_MIB=auto LELEKA_MEM_LEAK_TSV=$RAWDIR/919-check.tsv LELEKA_MEM_SESSIONS=8 LELEKA_MEM_SESSION_CAP=40000 LELEKA_MEM_BIG=100000,180000 LELEKA_MEM_BIG_EVERY=120
watch_stop
holder_state
