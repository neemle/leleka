# claude/perf3 task 1: bit identity of the QSA late selection on the real prompt path. LELEKA_TRACE_PREFILL_R=1 prints the FNV-1a hash of every row of every chunk's final residual R;
# 100,000 and 180,000 tokens, passes 1,0 (late on / off), and the 16 greedy output ids. (the hash trace slows each chunk; the tok/s of this job are not comparable)
export BIN=$HOME/work/leleka-perf3/bin/rt-a2
source $HOME/work/leleka-perf3/common.sh
run "A2 identity hash" $TIER LELEKA_ORIGINAL_SERVE_LONG_TOKENS=100000,180000 LELEKA_ORIGINAL_SERVE_LONG_REPEAT=2 LELEKA_QSA_LATE_SEQ=1,0 LELEKA_TRACE_PREFILL_R=1
date -u +%FT%TZ
