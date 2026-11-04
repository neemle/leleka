#!/usr/bin/env bash
# 245k equivalence test, Original side: a holder-free window payload (rnr5090). The Original (vanilla Strata 0.2.6 engine 0.1.50, the pin's code) needs the
# host RAM the lab holder's sealed archive occupies, so it never runs beside the holder (docs/quality-gate.md, "245k equivalence").
#
#   stub  ~/work/gpu-runs/holder2/jobs/<name>.sh:
#       eval "exec ${LELEKA_STRA169_KAR_FD:-9}>&-"
#       touch "$HOME/work/gpu-runs/holder2/jobs/STOP"
#       Q_RUNS="<tag>|<flags>;..." setsid nohup bash /data/leleka-e2e/quality-245k/tools/q245_window.sh <label> > .../window-<label>.launch 2>&1 < /dev/null &
#
# Q_RUNS is a semicolon-separated list of Original processes, each  TAG|FLAGS  with FLAGS passed to q245_orig.py, e.g.
#   Q_RUNS="oa|--free --sources port,orig --keys pcie_frac=0;ob|--sources port,orig"
# Output of process TAG: $Q/runs/orig-$TAG/ (cmd.txt, engine.err, logpos, plan.json, driver.out).
set -uo pipefail
Q=/data/leleka-e2e/quality-245k
LOCK=/data/leleka-e2e/gpu.lock
G=$HOME/work/gpu-runs
notes() { echo "[$(date -u +%FT%TZ)] [DEV quality-245k] $*" >> /data/leleka-e2e/decode/notes.md; }
got=0
for _ in $(seq 1 4320); do
  if mkdir "$LOCK" 2>/dev/null; then echo "quality-245k original $(date -u +%FT%TZ)" >"$LOCK/owner"; got=1; break; fi
  sleep 5
done
[ $got = 1 ] || { echo "GPU lock held by: $(cat $LOCK/owner 2>/dev/null)"; exit 3; }
mkdir "$G/MODEL.lock" 2>/dev/null || { echo "MODEL.lock is held"; rm -f "$LOCK/owner"; rmdir "$LOCK"; exit 3; }
trap 'rmdir "$G/MODEL.lock" 2>/dev/null; rm -f "$LOCK/owner"; rmdir "$LOCK" 2>/dev/null; notes "original window payload ended"' EXIT
notes "original window payload started: $Q_RUNS"
if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then echo "GPU busy"; exit 3; fi
avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); echo "MemAvailable GiB: $avail"
[ "$avail" -ge 90 ] || { echo "abort: MemAvailable $avail GiB < 90 (is the holder gone?)"; exit 4; }
for tool in q245_orig.py q_lib.py; do [ -r "$Q/tools/$tool" ] || { echo "missing $Q/tools/$tool"; exit 3; }; done
# frozen inputs that exist before the Original ran: prompts and the port's recorded replies
DATA=${Q_DATA:-$Q/inputs/data}
if [ -n "${Q_MANIFEST:-}" ]; then ( cd / && sha256sum --quiet -c "$Q_MANIFEST" ) || { echo "inputs differ from $Q_MANIFEST"; exit 3; }; fi
IFS=';' read -ra SPECS <<< "$Q_RUNS"
for spec in "${SPECS[@]}"; do
  tag=${spec%%|*}; flags=${spec#*|}
  d=$Q/runs/orig-$tag; mkdir -p "$d"
  { date -u +%FT%TZ; uname -r; nvidia-smi --query-gpu=name,driver_version,power.limit --format=csv,noheader; sha256sum ~/.local/share/strata/components/engine/0.1.50-linux-x86_64-cuda-cuda13/strata; free -g | sed -n 2p; } > "$d/header.txt"
  notes "original process $tag: $flags"
  python3 -I "$Q/tools/q245_orig.py" --data "$DATA" --out "$d" --tag "$tag" $flags > "$d/driver.out" 2>&1; rc=$?
  notes "original process $tag ended rc=$rc ($d)"
  tail -3 "$d/driver.out" | cut -c1-200
  sleep 20
done
if [ "${Q_FREEZE:-0}" = 1 ]; then bash "$Q/tools/q245_freeze.sh" && notes "inputs frozen (cap-both, MANIFEST.sha256)"; fi
sha256sum "$Q"/runs/orig-*/plan.json "$Q"/runs/orig-*/logpos 2>/dev/null | tail -20
