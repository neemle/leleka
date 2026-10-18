set -uo pipefail
# claude/memory-safety (binary a7: PSI guard, working-set reserve, recovery phase re-centred, reader decodes 64 tokens without EOS):
# (1) the shed path, floors 1.5 / 3 GiB below the memory the host has now, 3.5 GiB ballast; (2) decode speed and memfd residency while a reader streams 40 GiB of the KAR file.
source ~/work/mem-jobs/mem-common.sh
export BIN=$HOME/work/leleka-mem-bin/mem-a7
cd $HOME/work/leleka-mem-bin
preflight 45
watch_start
run_mem shed2 backend::original_serve_memory_smoke::original_serve_memory_smoke LELEKA_MEM_SCENARIO=shed LELEKA_MEM_PREFIX_MIB=6144 LELEKA_MEM_FILL_MAX=40 LELEKA_MEM_SOFT_BELOW_MIB=1536 LELEKA_MEM_HARD_BELOW_MIB=3072 LELEKA_MEM_BALLAST_MIB=3584
holder_state
a=$(avail_gib); if [ "$a" -lt 45 ]; then echo "SKIP reader: MemAvailable ${a} GiB"; else
run_mem reader2 backend::original_serve_memory_smoke::original_serve_memory_smoke LELEKA_MEM_SCENARIO=reader LELEKA_MEM_PREFIX_MIB=0 LELEKA_MEM_READER_FILE=$A/qwen-iq3-s-l2-v4.kar LELEKA_MEM_READER_GIB=40 LELEKA_MEM_READER_REQS=6 LELEKA_MEM_READER_NEW=64
fi
watch_stop
holder_state
