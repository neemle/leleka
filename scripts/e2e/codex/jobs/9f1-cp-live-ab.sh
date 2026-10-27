set -uo pipefail
# claude/cp-latency: the host side of one Codex session on the real engine. One model load; two API servers in front of the same engine
# (the current strata-next on :8081 and the baseline dbf487b logic on :8082); one synthesized Codex session (capture 945, history ~100k tokens,
# 20 consecutive requests, max_output_tokens 64) sent alternately through the two, so the engine sees the same prompt sequence either way.
# Prints the per-request table and per-arm medians of: client TTFT, pre-engine time (send -> generation start), engine time, post time.
# Needs (outside Git, copied by the operator): $CP/bin/{leleka-inference,strata-next-new,strata-next-base,cp_replay}, $CP/data/s945.json,
# the e2e bins for leleka-daemon / leleka-cli, and the scripts of this branch under $CP/scripts/cp.
CP=$HOME/work/leleka-cp
E2E=$HOME/work/leleka-e2e/bin-sm120
mkdir -p $CP/bin-e2e $CP/runs
ln -sf $CP/bin/leleka-inference $CP/bin-e2e/leleka-inference
ln -sf $CP/bin/strata-next-new $CP/bin-e2e/strata-next
ln -sf $E2E/leleka-daemon $CP/bin-e2e/leleka-daemon
ln -sf $E2E/leleka-cli $CP/bin-e2e/leleka-cli
export E2E_BIN=$CP/bin-e2e
export E2E_OUT=$CP/runs/9f1-cp-live-ab
export CP_BINS=$CP/bin CP_SESSION=$CP/data/s945.json CP_SIZE=${CP_SIZE:-100000} CP_TURNS=${CP_TURNS:-20}
export STRATA_STAGE_TRACE=log
export LELEKA_BRINGUP_TRACE=1
export E2E_SAMPLE_S=10
export E2E_RUN_CMD="bash $CP/scripts/cp/live-ab.sh"
rm -rf $E2E_OUT
date -u +%FT%TZ
bash $HOME/work/leleka-e2e/scripts/e2e/run-e2e.sh
echo "run-e2e rc=$?"
date -u +%FT%TZ
