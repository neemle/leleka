#!/usr/bin/env bash
# Safety net of the lab queue (test tooling, never in serving): the holder (the queue executor, `single-copy-holder.py` under `seal-exec`) must
# answer. Every 60 s: if no holder process runs, no window script is about to start one (jobs/STOP, a *_window.sh process, a running
# pf_holder_sparse.sh) and the condition held for two checks in a row, start the SPARSE holder (`pf_holder_sparse.sh`), wait for jobs/READY,
# and write the alert to decode/notes.md (also when READY does not come in 10 minutes: then the next round tries again).
# Cause of the 2026-11-10 19:20-20:20 idle GPU: a window script ran `nohup HOLDER_MEMFD=sparse bash ...` (the variable is not a command), the holder never came back.
set -u
PL=/data/leleka-e2e/prefill-latency
H=$HOME/work/gpu-runs/holder2
NOTES=/data/leleka-e2e/decode/notes.md
note() { echo "[$(date -u +%FT%TZ)] [DEV prefill-latency] holder watchdog: $*" >> "$NOTES"; }
holder_up() { pgrep -u "$USER" -f 'kar_holder2?\.py|single-copy-holder\.py|pf_holder_sparse\.sh|leleka seal-exec' >/dev/null; }
window_pending() { [ -e "$H/jobs/STOP" ] || pgrep -u "$USER" -f '_window\.sh' >/dev/null; }
misses=0
while true; do
  if holder_up || window_pending; then misses=0; sleep 60; continue; fi
  misses=$((misses + 1))
  if [ "$misses" -lt 2 ]; then sleep 60; continue; fi
  note "no holder process and no window pending for two checks: starting the sparse holder (holder3.out = $(tail -c 160 "$H/holder3.out" 2>/dev/null | tr '\n' ' '))"
  rm -f "$H/jobs/READY"
  ( cd "$H" && HOLDER_MEMFD=sparse setsid nohup bash "$PL/tools/pf_holder_sparse.sh" > "$H/holder3.out" 2>&1 < /dev/null & )
  for _ in $(seq 1 120); do [ -f "$H/jobs/READY" ] && break; sleep 5; done
  if [ -f "$H/jobs/READY" ]; then note "holder ready: $(grep -a 'holder3 ready' "$H/holder3.out" | tail -1)"; else note "ALERT holder not ready after 10 min; $(tail -c 200 "$H/holder3.out" | tr '\n' ' ')"; fi
  misses=0
done
