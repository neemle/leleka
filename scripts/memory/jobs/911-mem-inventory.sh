set -uo pipefail
# claude/memory-safety: allocation inventory + load ledger at idle, after a 180k-token request, and with the prefix cache full (mapped experts, 4 GiB cache)
source ~/work/mem-jobs/mem-common.sh
cd $HOME/work/leleka-mem-bin
preflight 45
watch_start
run_mem inventory backend::original_serve_memory_smoke::original_serve_memory_smoke LELEKA_MEM_SCENARIO=inventory LELEKA_MEM_TOKENS=180000 LELEKA_MEM_PREFIX_MIB=4096 LELEKA_MEM_FILL_TOKENS=20000 LELEKA_MEM_FILL_MAX=40
watch_stop
holder_state
