set -uo pipefail
# claude/adaptive-spec: same arms with the auto-sized tier and adaptive placement (high hit rate: cheap windows)
source ~/work/gpu-runs/holder2/spec-common.sh
run_arms ab-auto fixed3,fixed4,fixed6,adaptive 12 192 $G/spec/prompts-spec.txt LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS=auto LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=2
