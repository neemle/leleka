# claude/perf3 task 1: cold prefill of 100,000 and 180,000 tokens, chunk 8192, tier on (as jobs 968/973), default stream. QSA late selection (qsa_late.cu) per pass 1,0,0,1 inside one process
# (LELEKA_QSA_LATE_SEQ: 1 = fast selection kernels, 0 = the Original's launches); PREFILL-PROFILE per chunk. Binary rt-a2.
export BIN=$HOME/work/leleka-perf3/bin/rt-a2
source $HOME/work/leleka-perf3/common.sh
run "A2 100k+180k late 1,0,0,1" $TIER LELEKA_ORIGINAL_SERVE_LONG_TOKENS=100000,180000 LELEKA_ORIGINAL_SERVE_LONG_REPEAT=4 LELEKA_QSA_LATE_SEQ=1,0,0,1
date -u +%FT%TZ
