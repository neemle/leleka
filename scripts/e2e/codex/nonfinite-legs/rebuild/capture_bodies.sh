#!/usr/bin/env bash
# Rebuild the request bodies of the probeA Codex session turn 1 (failed 3x with NonFinite) and turn 2 (11087 tokens, completed)
# without a model: the Codex CLI runs against a recording stub. CPU only, everything under /dev/shm/q4-nf (STRA-414).
set -uo pipefail
B=/dev/shm/q4-nf
SRC=/dev/shm/q4-agentic/runs/probeA
CODEX=/home/para/work/codex-e2e/bin/codex
PORT=18991
rm -rf "$B/home" "$B/ws" "$B/cap" "$B/cap1" "$B/tmp"; mkdir -p "$B/home" "$B/ws" "$B/cap" "$B/tmp"; chmod 700 "$B/home"
sed -e "s|http://127.0.0.1:8081/v1|http://127.0.0.1:$PORT/v1|" "$SRC/codex-home/config.toml" >"$B/home/config.toml"
cp -r "$SRC/codex-home/skills" "$B/home/skills"
cp "$SRC/codex-home/installation_id" "$B/home/" 2>/dev/null || true
python3 -I "$B/extract_prompts.py" "$SRC" "$B"
python3 -u "$B/mock_fail.py" $PORT "$B/cap" fail >"$B/mock.log" 2>&1 &
MOCK=$!
trap 'kill $MOCK 2>/dev/null || true' EXIT
sleep 1
export CODEX_HOME=$B/home E2E_API_KEY=stub TMPDIR=$B/tmp
cd "$B/ws"
python3 -I "$B/run_codex.py" "$CODEX" "$B/turn1.events" "$B/turn1.err" "$B/prompt1.txt" -C "$B/ws"
mkdir -p "$B/cap1"; mv "$B"/cap/req-* "$B/cap1/"
python3 -I "$B/run_codex.py" "$CODEX" "$B/turn2.events" "$B/turn2.err" "$B/prompt2.txt" resume
ls -la "$B/cap1" "$B/cap"
