set -uo pipefail
# claude/memory-safety: the shed path with the floors moved next to the memory the host has now (soft 1.5 GiB / hard 3 GiB below), 3.5 GiB of ballast; MemAvailable never near 15 GiB
source ~/work/mem-jobs/mem-common.sh
cd $HOME/work/leleka-mem-bin
preflight 45
watch_start
run_mem shed backend::original_serve_memory_smoke::original_serve_memory_smoke LELEKA_MEM_SCENARIO=shed LELEKA_MEM_PREFIX_MIB=6144 LELEKA_MEM_FILL_MAX=40 LELEKA_MEM_SOFT_BELOW_MIB=1536 LELEKA_MEM_HARD_BELOW_MIB=3072 LELEKA_MEM_BALLAST_MIB=3584
watch_stop
holder_state
