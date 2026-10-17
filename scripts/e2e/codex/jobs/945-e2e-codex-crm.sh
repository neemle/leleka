set -uo pipefail
# claude/e2e: the real Codex CLI (0.163.0) builds a CRM (Python stdlib + SQLite) with the PREFIX CACHE on (--prefix-cache-mib auto,
# replaces the conversation cache). Long-horizon session; profiling on, engine log kept.
export E2E_BIN=$HOME/work/leleka-e2e/bin-sm120
export E2E_OUT=$HOME/work/leleka-e2e/runs/945-codex-crm
export E2E_ENGINE_ARGS="--prefix-cache-mib auto"
export CODEX_TIMEOUT_S=10200
export LELEKA_BRINGUP_TRACE=1 LELEKA_PREFIX_TRACE=1
export E2E_SAMPLE_S=10
export LELEKA_CAPTURE_DIR=$HOME/work/codex-e2e/capture/945-codex-crm   # PRIVATE: prompt + generated token ids of every request, for offline replay (never in Git)
export LELEKA_CUPTI_LIB=$HOME/work/cupti-trace/libleleka_cupti_trace.so LELEKA_CUPTI_TRIGGER=$HOME/work/codex-e2e/cupti/cupti.trigger   # armed, idle until scripts/e2e/cupti_trigger.sh
mkdir -p $HOME/work/codex-e2e/cupti
export E2E_STATUS_FILE=$HOME/work/codex-e2e/STATUS.txt
export E2E_RUN_CMD="bash $HOME/work/leleka-e2e/scripts/e2e/codex/run-codex.sh crm"
rm -rf $E2E_OUT $LELEKA_CAPTURE_DIR
date -u +%FT%TZ; sha256sum $E2E_BIN/* $HOME/work/codex-e2e/bin/codex
bash $HOME/work/leleka-e2e/scripts/e2e/run-e2e.sh
echo "run-e2e rc=$?"
date -u +%FT%TZ
