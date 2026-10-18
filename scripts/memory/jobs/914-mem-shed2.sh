set -uo pipefail
# claude/memory-safety: the shed path again (binary a6: PSI guard, working-set reserve, recovery phase re-centred), floors 1.5 / 3 GiB below the memory the host has now, 3.5 GiB ballast
source ~/work/mem-jobs/mem-common.sh
export BIN=$HOME/work/leleka-mem-bin/mem-a6
cd $HOME/work/leleka-mem-bin
preflight 45
watch_start
run_mem shed2 backend::original_serve_memory_smoke::original_serve_memory_smoke LELEKA_MEM_SCENARIO=shed LELEKA_MEM_PREFIX_MIB=6144 LELEKA_MEM_FILL_MAX=40 LELEKA_MEM_SOFT_BELOW_MIB=1536 LELEKA_MEM_HARD_BELOW_MIB=3072 LELEKA_MEM_BALLAST_MIB=3584
watch_stop
holder_state
