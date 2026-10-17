set -uo pipefail
# claude/e2e: the real Codex CLI writes a small CRM (Python stdlib + SQLite) against the production stack (Original serve behind strata-next).
# Needs ~/work/codex-e2e/{bin/codex,vendor/three.module.min.js} (operator-approved downloads, never in Git) and optionally CODEX_NODE_DIR (node + playwright).
export E2E_BIN=$HOME/work/leleka-e2e/bin-sm120
export E2E_OUT=$HOME/work/leleka-e2e/runs/945-codex-crm
export CODEX_TIMEOUT_S=10200
export CODEX_NODE_DIR=${CODEX_NODE_DIR:-$HOME/work/codex-e2e/node}
export E2E_RUN_CMD="bash $HOME/work/leleka-e2e/scripts/e2e/codex/run-codex.sh crm"
rm -rf $E2E_OUT
date -u +%FT%TZ; sha256sum $E2E_BIN/*
bash $HOME/work/leleka-e2e/scripts/e2e/run-e2e.sh
echo "run-e2e rc=$?"
date -u +%FT%TZ
