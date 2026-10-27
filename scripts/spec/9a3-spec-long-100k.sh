set -uo pipefail
# claude/adaptive-spec: 100k-token code context, fixed3/4/6 and adaptive, 3 repetitions of the 4-arm rotation, 256 new tokens, auto tier + adaptation every 2 rounds
export BIN=$HOME/work/leleka-spec-bin/sp2
source ~/work/gpu-runs/holder2/spec-common.sh
run_long 100k fixed3,fixed4,fixed6,adaptive 100000 12 256 LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS=auto LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=2
