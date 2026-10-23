set -uo pipefail
# claude/memory-safety: model-free. Guard the holder's real 55 GB memfd: lock decision (RLIMIT_MEMLOCK is 8 MiB here), smaps cost, swap of the mapping,
# next to a competing page-cache reader of the KAR file (what the Original did). No model, no GPU memory. Reader limited to 40 GiB, watchdog at 15 GiB.
source ~/work/mem-jobs/mem-common.sh
cd $HOME/work/leleka-mem-bin
preflight 45
watch_start
( dd if=$A/qwen-iq3-s-l2-v4.kar of=/dev/null bs=16M count=2560 2>&1 | tail -1 | sed 's/^/READER /' ) &
READER=$!
run_mem archive-probe backend::original_serve_memory_smoke::memory_archive_guard_probe LELEKA_MEM_PROBE_SECS=75
wait $READER
watch_stop
holder_state
