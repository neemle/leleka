#!/usr/bin/env bash
# Install the shared node_modules of the nestng-crm task on rnr5090 (runs ON the server as a CPU-only queue job, after install-node.sh), then prove the toolchain in the
# Codex sandbox (workspace-write, no network) on the bare seed. Writes codex-compare/toolchain/NESTNG_OK only when every step passed; cmp_codex_job.sh refuses nestng-crm without it.
set -euo pipefail
CMP=/data/leleka-e2e/codex-compare; NM=$CMP/nm; SEED=$CMP/tasks/nestng-crm/seed
CODEX=/home/para/work/codex-e2e/bin/codex
NOTES=/data/leleka-e2e/decode/notes.md
note() { echo "[$(date -u +%FT%TZ)] [DEV codex-compare] $*" >>"$NOTES"; }
NODE_BIN=$(ls -d "$CMP"/toolchain/node-v*-linux-x64/bin | tail -1)
export PATH=$NODE_BIN:$PATH NG_CLI_ANALYTICS=false npm_config_cache=/tmp/cmp-npm-cache npm_config_update_notifier=false npm_config_fund=false npm_config_audit=false CI=1
rm -f "$CMP/toolchain/NESTNG_OK"
python3 -I "$CMP/delta/taskfile.py" check "$CMP/tasks"
for d in backend frontend; do
  if [ ! -d "$NM/$d/node_modules" ]; then
    chmod -R u+w "$NM/$d" 2>/dev/null || true
    mkdir -p "$NM/$d"; cp "$SEED/$d/package.json" "$SEED/$d/package-lock.json" "$NM/$d/"
    ( cd "$NM/$d" && nice -n 19 ionice -c3 npm ci --no-audit --no-fund ) > "$NM/install-$d.log" 2>&1 || { tail -20 "$NM/install-$d.log"; exit 4; }
  fi
done
( cd "$NM/frontend" && npm ls @esbuild/linux-x64 2>&1 | tail -3 )
for d in backend frontend; do ( cd "$NM/$d" && find node_modules -type f -printf '%P %s\n' | sort | sha256sum | cut -c1-64 | sed "s|\$| $d file-list+sizes|" ); done | tee "$NM/DIGEST.txt"
chmod -R a-w "$NM/backend" "$NM/frontend"
# ---- the Codex sandbox on the bare seed: the same policy as the cells (workspace-write, no network), the same environment
S=$CMP/_active/sbx-$(date -u +%Y%m%dT%H%M%S); mkdir -p "$S/ws" "$S/home"
# hard-link farm exactly as the runner does it (cp -al would copy the read-only directory modes and then fail to fill them)
python3 -I -c "
import sys; sys.path.insert(0, '$CMP/delta')
import cell
for d in ('backend', 'frontend'):
    cell.copy_tree('$SEED/' + d, '$S/ws/' + d)   # writable copy, as the runner makes it (the installed seed is read-only)
    cell.link_tree('$NM/' + d + '/node_modules', '$S/ws/' + d + '/node_modules')"
sed 's|@MODEL@|qwen-local|;s|@BASE_URL@|http://127.0.0.1:1|;s|@EFFORT@|medium|' "$CMP/config.toml.tmpl" > "$S/home/config.toml"
cd "$S/ws"
rc=0
CODEX_HOME=$S/home "$CODEX" sandbox -c 'sandbox_mode="workspace-write"' -c 'sandbox_workspace_write.network_access=false' -- bash -c '
set -e; node --version
cd backend; npm run build; test -f dist/main.js; npx jest --passWithNoTests; echo BACKEND-OK
cd ../frontend; npm run build; ls dist/*/browser | head -3; echo FRONTEND-OK' > "$S/sandbox.log" 2>&1 || rc=$?
tail -12 "$S/sandbox.log"
if [ $rc = 0 ] && grep -q BACKEND-OK "$S/sandbox.log" && grep -q FRONTEND-OK "$S/sandbox.log"; then
  { node --version; cat "$NM/DIGEST.txt"; } > "$CMP/toolchain/NESTNG_OK"
  note "codex-compare: nestng-crm toolchain proven in the Codex sandbox (npm ci of both lockfiles, seed builds, rc=0); evidence $S/sandbox.log"
else
  note "codex-compare: nestng-crm sandbox check FAILED rc=$rc; see $S/sandbox.log"; exit 5
fi
