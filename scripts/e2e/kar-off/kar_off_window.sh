#!/usr/bin/env bash
# Holder-free window for the KAR on / off payloads (docs/experiments/kar-off-ab-5090.md), started DETACHED by a queue stub that has touched jobs/STOP and closed the holder's descriptor
# (the mechanism of cmp_window.sh):   kar_off_window.sh LABEL PAYLOAD.sh
# 1. waits until the lab holder has ended and its memfd is gone; 2. runs the payload; 3. ALWAYS restarts the lab holder afterwards, so the queue goes on.
set -u
LABEL=${1:?label}; PAYLOAD=${2:?payload}
K=/data/leleka-e2e/kar-off-ab
H=$HOME/work/gpu-runs/holder2
note() { echo "[$(date -u +%FT%TZ)] [DEV kar-off-ab] $*" >> /data/leleka-e2e/decode/notes.md; }
restart_holder() {
  if pgrep -u "$USER" -f 'kar_holder2?\.py|single-copy-holder\.py' >/dev/null; then echo "a holder is already running"; return; fi
  rmdir "$HOME/work/gpu-runs/MODEL.lock" 2>/dev/null
  rm -f "$H/jobs/STOP" "$H/jobs/READY"
  # the restarted holder must not inherit this window's KO_* settings (it passes its environment on to every later queue stub)
  ( cd "$H" && unset $(env | grep -o '^KO_[A-Z_]*') && setsid nohup bash /data/leleka-e2e/single-copy/tools/single-copy-holder.sh > "$H/holder3.out" 2>&1 < /dev/null & )
  note "window $LABEL over: holder restarted with single-copy-holder.sh (holder3.out); queue open again"
}
trap restart_holder EXIT
note "window $LABEL: waiting for the holder to end (jobs/STOP is set), then $PAYLOAD"
for _ in $(seq 1 1440); do
  if ! pgrep -u "$USER" -f 'kar_holder2?\.py|single-copy-holder\.py' >/dev/null && [ ! -d "$HOME/work/gpu-runs/MODEL.lock" ]; then break; fi
  sleep 5
done
if pgrep -u "$USER" -f 'kar_holder2?\.py|single-copy-holder\.py' >/dev/null; then note "window $LABEL: the holder did not end in 2 h, giving up (holder left as it is)"; trap - EXIT; exit 3; fi
sleep 5
note "window $LABEL: holder gone, MemAvailable $(awk '/^MemAvailable:/{printf "%d GiB", $2/1048576}' /proc/meminfo); starting"
bash "$K/tools/$PAYLOAD" > "$K/window-$LABEL.out" 2>&1
note "window $LABEL: $PAYLOAD ended rc=$?; log $K/window-$LABEL.out"
