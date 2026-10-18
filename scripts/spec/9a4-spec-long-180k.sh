set -uo pipefail
# claude/adaptive-spec: 180k-token code context (the agent session scale), same arms, 2 repetitions (8 passes), 256 new tokens
export BIN=$HOME/work/leleka-spec-bin/sp2
source ~/work/gpu-runs/holder2/spec-common.sh
run_long 180k fixed3,fixed4,fixed6,adaptive 180000 8 256 LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS=auto LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=2
