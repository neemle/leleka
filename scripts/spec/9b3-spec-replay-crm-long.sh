set -uo pipefail
# claude/adaptive-spec: the same CRM session, requests 56-67 (context 80k-90k, the long-context regime), prefix cache auto
export BIN=$HOME/work/leleka-spec-bin/sp4
source ~/work/gpu-runs/holder2/spec-common.sh
run_replay crm-long $HOME/work/codex-e2e/capture/945-codex-crm fixed3@0.5,fixed4@0.5,fixed6@0.5,fixed4@0,adaptive@0 3 56 12 LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS=auto LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=2 LELEKA_REPLAY_PREFIX_MIB=auto
