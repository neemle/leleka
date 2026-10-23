set -uo pipefail
# claude/e2e: the real Codex CLI (0.163.0) writes a Three.js tic-tac-toe game (rerun after the 32768 output cap) against the production stack
# (leleka-inference Original serve, default conversation cache, behind strata-next). Profiling on, engine log kept.
export E2E_BIN=$HOME/work/leleka-e2e/bin-sm120
export E2E_OUT=$HOME/work/leleka-e2e/runs/943b-codex-ttt
export CODEX_TIMEOUT_S=5400
export LELEKA_BRINGUP_TRACE=1            # PREFILL-PROFILE / round lines in the engine log
export E2E_SAMPLE_S=10
export LELEKA_CAPTURE_DIR=$HOME/work/codex-e2e/capture/943b-codex-ttt   # PRIVATE: prompt + generated token ids of every request, for offline replay (never in Git)                   # RSS / VRAM / MemAvailable every 10 s
export E2E_STATUS_FILE=$HOME/work/codex-e2e/STATUS.txt
export E2E_RUN_CMD="bash $HOME/work/leleka-e2e/scripts/e2e/codex/run-codex.sh ttt"
rm -rf $E2E_OUT $LELEKA_CAPTURE_DIR
date -u +%FT%TZ; sha256sum $E2E_BIN/* $HOME/work/codex-e2e/bin/codex $HOME/work/codex-e2e/vendor/three.module.min.js
bash $HOME/work/leleka-e2e/scripts/e2e/run-e2e.sh
echo "run-e2e rc=$?"
date -u +%FT%TZ
