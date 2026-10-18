set -uo pipefail
# claude/adaptive-spec: first run of the adaptive window on the device: fixed4 vs adaptive, static tier (2048 slots/layer, seed off, no adaptation), 2 passes of the 10-prompt code+prose corpus (trace on).
source ~/work/gpu-runs/holder2/spec-common.sh
run_arms smoke fixed4,adaptive 2 96 $G/spec/prompts-spec.txt LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS=2048 LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=0 LELEKA_ORIGINAL_SERVE_SEED=off
