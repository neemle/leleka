set -uo pipefail
# claude/memory-safety: decode speed and memfd residency while a competing reader streams the KAR file through the page cache (40 GiB), mapped experts, cache off
source ~/work/mem-jobs/mem-common.sh
cd $HOME/work/leleka-mem-bin
preflight 45
watch_start
run_mem reader backend::original_serve_memory_smoke::original_serve_memory_smoke LELEKA_MEM_SCENARIO=reader LELEKA_MEM_PREFIX_MIB=0 LELEKA_MEM_READER_FILE=$A/qwen-iq3-s-l2-v4.kar LELEKA_MEM_READER_GIB=40 LELEKA_MEM_READER_REQS=6 LELEKA_MEM_READER_NEW=96
watch_stop
holder_state
