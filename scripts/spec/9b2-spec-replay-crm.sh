set -uo pipefail
# claude/adaptive-spec: replay of the real Codex CRM session (945, first 16 requests, context 10k-30k), prefix cache auto, otherwise as 9b1
export BIN=$HOME/work/leleka-spec-bin/sp4
source ~/work/gpu-runs/holder2/spec-common.sh
run_replay crm-auto $HOME/work/codex-e2e/capture/945-codex-crm fixed3@0.5,fixed4@0.5,fixed6@0.5,fixed4@0,adaptive@0 3 0 16 LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS=auto LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=2 LELEKA_REPLAY_PREFIX_MIB=auto
