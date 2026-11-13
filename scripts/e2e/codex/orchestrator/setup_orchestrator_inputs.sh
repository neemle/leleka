#!/usr/bin/env bash
# Run ON the 5090 server, once:  setup_orchestrator_inputs.sh REPO_SCRIPT_DIR
# Builds the frozen inputs of the orchestrator sub-agent smoke job under /data/leleka-e2e/prefill-latency/orchestrator-subagents-smoke (AGENTS.md: a measurement
# input lives in one named directory, is read-only and is recorded with its sha256; the job refuses to start when one differs):
#   tools/delta/{cell.py,logproxy.py,taskfile.py}   the cell runner of the Codex comparison; logproxy.py additionally writes UNIX wall-clock milliseconds
#                                                   (t_start_unix_ms, t_end_unix_ms) into every rounds.jsonl line, so requests can be joined with requests.log
#   tools/config.toml.tmpl                          the Codex config template of the comparison
#   tasks/                                          smoke-mini, nestng-crm (control) and nestng-crm-orch (make_orchestrator_tasks.py), with a fresh MANIFEST.sha256
#   reference/                                      what the owner-default series of release 83bdd85bb482 recorded: engine environment line, leleka.json digest, tarball digest
#   INPUTS.sha256                                   digest of every file above
set -euo pipefail
SRC=${1:?directory with make_orchestrator_tasks.py}
TAG=83bdd85bb482
ORCH=/data/leleka-e2e/prefill-latency/orchestrator-subagents-smoke
CMP=/data/leleka-e2e/codex-compare
OWNER_RUN=/data/leleka-e2e/prefill-latency/runs/e2e-codex-ttt-and-crm-release-$TAG-owner-default/LEL/stack-r1
[ -e "$ORCH/INPUTS.sha256" ] && { echo "already frozen: $ORCH/INPUTS.sha256"; exit 0; }
mkdir -p "$ORCH/tools/delta" "$ORCH/reference"
cp "$CMP/delta/cell.py" "$CMP/delta/taskfile.py" "$ORCH/tools/delta/"
python3 -I - "$CMP/delta/logproxy.py" "$ORCH/tools/delta/logproxy.py" <<'PY'
import sys
src = open(sys.argv[1]).read()
a = '"t_start_ms": t_start,\n'
b = 'rec.update({"t_first_byte_ms": t_first, "t_end_ms": st.ms(),'
assert src.count(a) == 1 and src.count(b) == 1
src = src.replace(a, a + '                   "t_start_unix_ms": int(time.time() * 1000),\n')
src = src.replace(b, 'rec["t_end_unix_ms"] = int(time.time() * 1000)\n            ' + b)
open(sys.argv[2], "w").write(src)
PY
python3 -I -c "import ast,sys; ast.parse(open('$ORCH/tools/delta/logproxy.py').read())"
cp "$CMP/config.toml.tmpl" "$ORCH/tools/config.toml.tmpl"
python3 -I "$SRC/make_orchestrator_tasks.py" "$CMP/tasks" "$ORCH/tasks"
grep -m1 'engine environment:' "$OWNER_RUN/up-foreground.txt" >"$ORCH/reference/engine-environment.txt"
sha256sum "$CMP/ours-state-$TAG/leleka.json" | cut -c1-64 >"$ORCH/reference/leleka-json.sha256"
sed -n 's/^\([0-9a-f]\{64\}\)  .*\.tar\.xz$/\1/p' "$OWNER_RUN/version.txt" >"$ORCH/reference/tarball.sha256"
[ "$(wc -c <"$ORCH/reference/tarball.sha256")" = 65 ] || { echo "no tarball digest in $OWNER_RUN/version.txt"; exit 1; }
( cd "$ORCH" && find tools tasks reference -type f ! -name orchestrator_smoke_job.sh | sort | xargs sha256sum >INPUTS.sha256 )
chmod -R a-w "$ORCH/tools/delta" "$ORCH/tasks" "$ORCH/reference" "$ORCH/INPUTS.sha256"
( cd "$ORCH" && sha256sum --quiet -c INPUTS.sha256 && echo "frozen: $(wc -l <INPUTS.sha256) files" )
