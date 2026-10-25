set -uo pipefail
# claude/adaptive-spec: the shipped default (no LELEKA_SPEC* variable: adaptive window on) against the explicit fixed window (LELEKA_SPEC=4) on the first 6 requests of the tic-tac-toe replay, teacher forced, auto tier: one process each
export BIN=$HOME/work/leleka-spec-bin/sp5
source ~/work/gpu-runs/holder2/spec-common.sh
run_replay default-adaptive $HOME/work/codex-e2e/capture/943b-codex-ttt "" 2 0 6 LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS=auto LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=2
run_replay explicit-fixed4 $HOME/work/codex-e2e/capture/943b-codex-ttt "" 2 0 6 LELEKA_SPEC=4 LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS=auto LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=2
