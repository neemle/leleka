# claude/chain-kernels: CUPTI timeline of the decode windows, port previous head (LELEKA_CHAIN=0) against the chain kernels, high-hit regime (corpus-own static
# profile), MTP draft vocabulary bound; the window starts after the 7th finished request as in ledger job 9004. Analysis: tools/chain-probe/window_table.py.
source ~/work/ledger/ledger-common.sh
export BIN=${BIN:-$HOME/work/chain-bin/rt-t2}
mem_ok 60 || { echo "abort: MemAvailable < 60 GiB"; exit 3; }
header
CP=$LD/corpus-profile.bin
CHAIN_ON=${CHAIN_ON:-all}
port_corpus chain-trace-base 7 10 LELEKA_ORIGINAL_SERVE_EXPERT_PROFILE=$CP LELEKA_ORIGINAL_SERVE_RT_DIR=$A/data/mtp-rt LELEKA_CHAIN=0
port_corpus chain-trace-on 7 10 LELEKA_ORIGINAL_SERVE_EXPERT_PROFILE=$CP LELEKA_ORIGINAL_SERVE_RT_DIR=$A/data/mtp-rt LELEKA_CHAIN=$CHAIN_ON
date -u +%FT%TZ
