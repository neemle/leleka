#!/usr/bin/env bash
# The remote half of the Windows agent-load run (run-q4-win.sh): Codex and the HRMS driver on a Linux host, talking to
# leleka-api on the laptop through the reverse ssh tunnel. Test tooling, no GPU, everything under /dev/shm.
#
#   run-q4-remote-driver.sh RUN_DIR CAP_S BASE_URL
#
# RUN_DIR holds h/ (the harness files) and api-key (the test key of this run). Writes RUN_DIR/driver.done at the end.
set -uo pipefail
R=${1:?run directory}
CAP_S=${2:?cap in seconds}
BASE_URL=${3:?base url}
case "$R" in /dev/shm/*) ;; *) echo "refusing: the run directory must be under /dev/shm" >&2; exit 3 ;; esac
CODEX_BIN=${CODEX_BIN:-/home/para/work/codex-e2e/bin/codex}
EFFORT=${CODEX_EFFORT:-low}
H=$R/h
export CODEX_HOME=$R/codex-home TMPDIR=$R/tmp PYTHONPYCACHEPREFIX=$R/pycache
mkdir -p "$R/workspace" "$CODEX_HOME" "$TMPDIR"
chmod 700 "$CODEX_HOME"
E2E_API_KEY=$(cat "$R/api-key")
export E2E_API_KEY
sed -e "s|@MODEL@|qwen4-35b|" -e "s|@BASE_URL@|$BASE_URL|" -e "s|@EFFORT@|$EFFORT|" "$H/config.toml.tmpl" >"$CODEX_HOME/config.toml"
"$CODEX_BIN" --version >"$R/codex-version.txt" 2>&1
python3 -u "$H/hrms_driver.py" --codex "$CODEX_BIN" --workspace "$R/workspace" --out "$R" --prompt "$H/prompt-hrms.txt" \
  --prompt2 "$H/prompt-hrms-phase2.txt" --acceptance "$H/hrms_acceptance.py" --cap-s "$CAP_S" --stale-turns 5 >"$R/driver.log" 2>&1
echo "rc=$? $(date -u +%FT%TZ)" >"$R/driver.done"
