set -uo pipefail
# claude/adaptive-spec: replay of the real Codex tic-tac-toe session (943b, first 16 requests, context 9k-30k), teacher forced, auto tier + adaptation every 2 rounds, conversation cache; arms fixed3/4/6 @0.5, fixed4 @0 (the shipped floor), adaptive; 3 repetitions
export BIN=$HOME/work/leleka-spec-bin/sp4
source ~/work/gpu-runs/holder2/spec-common.sh
TRACE=1 run_replay ttt-auto $HOME/work/codex-e2e/capture/943b-codex-ttt fixed3@0.5,fixed4@0.5,fixed6@0.5,fixed4@0,adaptive@0 3 0 16 LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS=auto LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=2
