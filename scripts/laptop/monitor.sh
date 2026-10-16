#!/usr/bin/env bash
# Sample one process's memory and the GPU's VRAM once a second until it exits (laptop profile benches).
#   monitor.sh PID OUT.tsv
# Columns: unix time, VRAM used MiB (nvidia-smi, whole GPU), VmRSS, RssAnon, RssFile, RssShmem, VmLck, VmPin (MiB),
# MemAvailable (MiB, whole VM). Prints the peaks when the process is gone.
set -u
pid="$1"; out="$2"
printf 't\tvram\trss\tanon\tfile\tshmem\tlck\tpin\tavail\n' > "$out"
field() { awk -v k="$1:" '$1==k {printf "%d", $2/1024}' "/proc/$pid/status" 2>/dev/null; }
while kill -0 "$pid" 2>/dev/null; do
  vram=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
  avail=$(awk '$1=="MemAvailable:" {printf "%d", $2/1024}' /proc/meminfo)
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(date +%s)" "${vram:-0}" "$(field VmRSS)" "$(field RssAnon)" \
    "$(field RssFile)" "$(field RssShmem)" "$(field VmLck)" "$(field VmPin)" "$avail" >> "$out"
  sleep 1
done
awk -F'\t' 'NR>1 {for (i=2;i<=9;i++) if ($i+0>m[i]) m[i]=$i+0; if (min==""||$9+0<min) min=$9+0}
  END {printf "peak MiB: vram=%d rss=%d anon=%d file=%d shmem=%d lck=%d pin=%d; min MemAvailable=%d\n", m[2],m[3],m[4],m[5],m[6],m[7],m[8],min}' "$out"
