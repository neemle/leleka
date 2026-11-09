#!/usr/bin/env bash
# Prefill fixed-latency program: a copy of codex-compare/tools/cmp_window.sh for the vanilla arm (variant VANL) that records the host memory counters of the session
# (pf_memstat.sh: memstat.csv / memstat.mem.csv next to the stack directory) and writes its results under the prefill-latency task directory.  pf_van_window.sh LABEL
# A holder-free window started DETACHED by a queue stub that has touched jobs/STOP and closed the holder's descriptor. Test tooling, never in serving.
#   1. waits until the lab holder has ended and its memfd is gone; 2. runs codex-compare/tools/cmp_codex_job.sh (unchanged, CMP_* from the stub); 3. ALWAYS restarts the lab holder.
set -u
LABEL=${1:-window}
C=/data/leleka-e2e/codex-compare
PL=/data/leleka-e2e/prefill-latency
H=$HOME/work/gpu-runs/holder2
NOTES=/data/leleka-e2e/decode/notes.md
note() { echo "[$(date -u +%FT%TZ)] [DEV prefill-latency] $*" >> "$NOTES"; }
SAMPLER=
restart_holder() {
  [ -n "$SAMPLER" ] && kill "$SAMPLER" 2>/dev/null
  if pgrep -u "$USER" -f 'kar_holder2?\.py|single-copy-holder\.py' >/dev/null; then echo "a holder is already running"; return; fi
  rmdir "$HOME/work/gpu-runs/MODEL.lock" 2>/dev/null
  rm -f "$H/jobs/STOP" "$H/jobs/READY"
  ( cd "$H" && unset CMP_ARM CMP_TASKS CMP_OPTIONAL CMP_REPS CMP_VANILLA_LOSSY CMP_WALL CMP_ROUNDS CMP_RUN CMP_TARBALL && setsid nohup bash /data/leleka-e2e/single-copy/tools/single-copy-holder.sh > "$H/holder3.out" 2>&1 < /dev/null & )
  note "window $LABEL over: holder restarted with single-copy-holder.sh (holder3.out); queue open again"
}
trap restart_holder EXIT
note "window $LABEL: waiting for the holder to end (jobs/STOP is set), then cmp_codex_job.sh: arm=${CMP_ARM:-?} reps=[${CMP_REPS:-}] tasks=[${CMP_TASKS:-}] run=${CMP_RUN:-}"
for _ in $(seq 1 1440); do
  if ! pgrep -u "$USER" -f 'kar_holder2?\.py|single-copy-holder\.py' >/dev/null && [ ! -d "$HOME/work/gpu-runs/MODEL.lock" ]; then break; fi
  sleep 5
done
if pgrep -u "$USER" -f 'kar_holder2?\.py|single-copy-holder\.py' >/dev/null; then note "window $LABEL: the holder did not end in 2 h, giving up (holder left as it is)"; trap - EXIT; exit 3; fi
sleep 5
note "window $LABEL: holder gone, MemAvailable $(awk '/^MemAvailable:/{printf "%d GiB", $2/1048576}' /proc/meminfo); starting"
OUTD=${CMP_RUN:-$PL/runs/van}/VANL; mkdir -p "$OUTD"
bash "$PL/tools/pf_memstat.sh" "$OUTD/memstat-r$(echo "${CMP_REPS:-1}" | tr ' ' '+')" & SAMPLER=$!
bash "$C/tools/cmp_codex_job.sh" > "$PL/window-$LABEL.out" 2>&1
note "window $LABEL: cmp_codex_job.sh ended rc=$?; log $PL/window-$LABEL.out"
