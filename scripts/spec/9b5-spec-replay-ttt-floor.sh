set -uo pipefail
# claude/adaptive-spec: the adaptive window's draft-floor ceiling (the request's spec_min_p is the upper bound of the policy's floor, 0 = 0.9): adaptive@0.5, @0.7, @0 against fixed4@0.5, tic-tac-toe replay first 16 requests, auto tier
export BIN=$HOME/work/leleka-spec-bin/sp4
source ~/work/gpu-runs/holder2/spec-common.sh
run_replay ttt-floor $HOME/work/codex-e2e/capture/943b-codex-ttt fixed4@0.5,adaptive@0.5,adaptive@0.7,adaptive@0 3 0 16 LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS=auto LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=2
