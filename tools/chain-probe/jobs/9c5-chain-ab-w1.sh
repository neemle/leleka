# claude/chain-kernels: paired A/B of the port's own previous head against the chain kernels (same binary, LELEKA_CHAIN=0 / all), 3 interleaved
# repetitions (order B C / C B / B C) of the 6-prompt corpus x 2 passes x 128 tokens, spec 4 + suffix 3, min_p 0.5, static 2048 slots/layer ranked by the
# corpus's OWN routing (the high-hit regime of real agent sessions), the MTP draft vocabulary bound (LELEKA_ORIGINAL_SERVE_RT_DIR).
# Greedy ids must be identical between the arms of a repetition (static tier). Model job: ask the coordinator for the slot.
set -uo pipefail
export BIN=${BIN:-$HOME/work/chain-bin/rt-t3}
source ~/work/gpu-runs/holder2/dec-common.sh
export PROFILE=$HOME/work/ledger/corpus-profile.bin
COMMON="LELEKA_ORIGINAL_SERVE_RT_DIR=$A/data/mtp-rt LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=0 LELEKA_ORIGINAL_SERVE_MAX_CONTEXT=4096 LELEKA_ORIGINAL_SERVE_CAPACITY=2048"
CHAIN_ON=${CHAIN_ON:-all}
mem_check || { echo "abort: MemAvailable"; exit 3; }
arm() {
  case $1 in
    B) run_corpus chain-B-$2 $COMMON LELEKA_CHAIN=0 ;;
    C) run_corpus chain-C-$2 $COMMON LELEKA_CHAIN=$CHAIN_ON ;;
  esac
}
for spec in "1:B C" "2:C B" "3:B C"; do
  rep=${spec%%:*}; for a in ${spec#*:}; do arm $a $rep; done
done
date -u +%FT%TZ
