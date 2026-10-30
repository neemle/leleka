#!/usr/bin/env bash
# Install the Codex lossy-delta study on rnr5090 from the laptop worktree (small writes only: scripts and task files, no model data).
#
#   bash scripts/e2e/codex/delta/install.sh
#
# Server layout (all inside the work folder ~/work/leleka = /data/leleka-e2e):
#   codex-lossy-delta/tasks/     frozen task set (read-only), without reference/ solutions; tasks/_external/ holds the third-party seed file
#   codex-lossy-delta/delta/     runner scripts (read-only)
#   codex-lossy-delta/run-e2e/   run-e2e.sh (state dir patched to codex-lossy-delta/w) + helpers
#   codex-lossy-delta/config.toml.tmpl, INSTALL.sha256
#   codex-lossy-delta/bin-main/  our binaries (uploaded separately, see COMMIT.txt)
# Re-running replaces the scripts; nothing is hard-deleted (earlier installs go to ~/work/leleka/garbage/ with a line in LOG.txt).
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CODEX_DIR=$(cd "$HERE/.." && pwd)               # scripts/e2e/codex
E2E_DIR=$(cd "$CODEX_DIR/.." && pwd)            # scripts/e2e
python3 "$CODEX_DIR/tasks/freeze.py" >/dev/null
python3 "$HERE/taskfile.py" check "$CODEX_DIR/tasks" >/dev/null
R=work/leleka/codex-lossy-delta
STAGE=$R/_stage
ssh rnr5090 bash -s "$R" <<'REMOTE'
set -euo pipefail
R=$1
mkdir -p "$HOME/$R"; cd "$HOME/$R"
chmod -R u+w tasks delta run-e2e config.toml.tmpl 2>/dev/null || true
if [ -e _stage ]; then G=$HOME/work/leleka/garbage/codex-lossy-delta-stage-$(date -u +%Y%m%dT%H%M%S); mkdir -p "$G"; mv _stage "$G/"; echo "$(date -u +%FT%TZ) codex-lossy-delta: leftover _stage moved to $G" >> "$HOME/work/leleka/garbage/LOG.txt"; fi
mkdir -p _stage/delta _stage/tasks _stage/run-e2e
REMOTE
tar -C "$CODEX_DIR" --exclude=__pycache__ --exclude='reference' --exclude='selftest.py' -cf - tasks | ssh rnr5090 "tar -xf - -C $STAGE/tasks --strip-components=1"
tar -C "$CODEX_DIR" --exclude=__pycache__ -cf - delta | ssh rnr5090 "tar -xf - -C $STAGE/delta --strip-components=1"
tar -C "$E2E_DIR" -cf - run-e2e.sh sample_env.sh status_writer.sh | ssh rnr5090 "tar -xf - -C $STAGE/run-e2e"
scp -q "$CODEX_DIR/config.toml.tmpl" "rnr5090:$STAGE/config.toml.tmpl"
ssh rnr5090 bash -s "$R" <<'REMOTE'
set -euo pipefail
R=$1
cd "$HOME/$R/_stage"
sed -i 's|^W=.*|W=/data/leleka-e2e/codex-lossy-delta/w|' run-e2e/run-e2e.sh
grep -n '^W=' run-e2e/run-e2e.sh
mkdir -p tasks/_external
cp "$HOME/work/codex-e2e/vendor/three.module.min.js" tasks/_external/
python3 -I delta/taskfile.py check tasks
cd "$HOME/$R"
G=$HOME/work/leleka/garbage/codex-lossy-delta-prev-$(date -u +%Y%m%dT%H%M%S)
mkdir -p "$G"
for x in delta tasks run-e2e config.toml.tmpl; do [ -e "$x" ] && mv "$x" "$G/"; done
echo "$(date -u +%FT%TZ) codex-lossy-delta: previous install moved to $G" >> "$HOME/work/leleka/garbage/LOG.txt"
mv _stage/delta delta; mv _stage/tasks tasks; mv _stage/run-e2e run-e2e; mv _stage/config.toml.tmpl config.toml.tmpl; rmdir _stage
mkdir -p w _active
chmod -R a-w tasks delta run-e2e config.toml.tmpl
( find tasks delta run-e2e -type f -print0 | sort -z | xargs -0 sha256sum; sha256sum config.toml.tmpl ) > INSTALL.sha256.new
mv -f INSTALL.sha256.new INSTALL.sha256
wc -l INSTALL.sha256
REMOTE
echo installed
