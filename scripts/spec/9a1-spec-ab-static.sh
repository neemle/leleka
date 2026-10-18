set -uo pipefail
# claude/adaptive-spec: fixed 3 / 4 / 6 and adaptive in ONE model load, static tier (2048 slots, seed off, ADAPT_EVERY=0): prompt p of pass q by arm (q+p) mod 4; 3 repetitions of the rotation = 12 passes of the 10-prompt corpus, 192 new tokens
source ~/work/gpu-runs/holder2/spec-common.sh
run_arms ab-static fixed3,fixed4,fixed6,adaptive 12 192 $G/spec/prompts-spec.txt LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS=2048 LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=0 LELEKA_ORIGINAL_SERVE_SEED=off
