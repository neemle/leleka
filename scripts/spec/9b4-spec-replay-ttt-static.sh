set -uo pipefail
# claude/adaptive-spec: tic-tac-toe replay (first 16 requests) with the cold-ish static tier of the live Codex run (2048 slots/layer, placeholder profile, no adaptation): the expensive-window regime
export BIN=$HOME/work/leleka-spec-bin/sp4
source ~/work/gpu-runs/holder2/spec-common.sh
run_replay ttt-static $HOME/work/codex-e2e/capture/943b-codex-ttt fixed3@0.5,fixed4@0.5,fixed6@0.5,fixed4@0,adaptive@0 3 0 16 LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS=2048 LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=0 LELEKA_ORIGINAL_SERVE_SEED=off
