#!/usr/bin/env bash
# Host RAM inventory of the serve stack: where every GiB is, per kernel class and per process, so that "the model bytes appear once" can be read off a table.
# Read-only (/proc and fincore only). One snapshot per call; the A/B job calls it at marks (idle after READY, after each turn, after the last turn).
#
#   ram-inventory.sh LABEL [KAR_FILE] [SHARD_FILE...]      prints a block starting with "== RAM-INVENTORY LABEL"
#
# Blocks:
#   meminfo    MemTotal MemFree MemAvailable Cached Shmem AnonPages Mlocked Unevictable AnonHugePages Buffers (GiB)
#   process    for the engine (leleka-inference), the supervisor (leleka), the gateway/daemon (leleka-daemon, strata-next, leleka-cli), the lab holder (python kar_holder*) and
#              the harness: Rss, Pss, PssAnon, PssFile, PssShmem, Locked (smaps_rollup), VmLck, and the sum over processes. Shared pages (a memfd the supervisor and the engine both map) are
#              split by Pss, so the sum over processes does not double count them.
#   memfd      every memfd descriptor of those processes: apparent size and ALLOCATED bytes (st_blocks), so a sparse memfd shows its holes (allocated << apparent)
#   pagecache  resident bytes of the model files (fincore, mincore based, no I/O): the KAR archive, the shards, the MTP files. A model byte that is both in the engine's own memory
#              and here is held twice.
#   model      the rollup: anon + shmem the stack holds, page cache of model files, and MemAvailable
set -uo pipefail
label=${1:-snapshot}; shift || true
gib() { awk -v b="$1" 'BEGIN{printf "%.2f", b/1073741824}'; }
echo "== RAM-INVENTORY $label $(date -u +%FT%TZ)"
awk '/^(MemTotal|MemFree|MemAvailable|Buffers|Cached|SwapFree|Shmem|AnonPages|Mlocked|Unevictable|AnonHugePages):/{printf "meminfo %-14s %8.2f GiB\n", $1, $2/1048576}' /proc/meminfo
total_pss=0; total_anon=0; total_shm=0; total_file=0
for name in leleka-inference leleka leleka-daemon strata-next leleka-cli python3 nvidia-smi; do
  for pid in $(pgrep -u "$USER" -x "$name" 2>/dev/null); do
    cmd=$(tr '\0' ' ' < /proc/$pid/cmdline 2>/dev/null | cut -c1-90)
    case "$name" in python3) case "$cmd" in *kar_holder*) ;; *) continue ;; esac ;; nvidia-smi) continue ;; esac
    [ -r /proc/$pid/smaps_rollup ] || continue
    read -r rss pss panon pfile pshm locked < <(awk '
      /^Rss:/{r=$2} /^Pss:/{p=$2} /^Pss_Anon:/{a=$2} /^Pss_File:/{f=$2} /^Pss_Shmem:/{s=$2} /^Locked:/{l=$2}
      END{print r+0, p+0, a+0, f+0, s+0, l+0}' /proc/$pid/smaps_rollup)
    vmlck=$(awk '/^VmLck:/{print $2}' /proc/$pid/status 2>/dev/null)
    printf "process pid=%-7s %-16s rss=%7s pss=%7s anon=%7s file=%7s shmem=%7s locked=%7s vmlck=%7s GiB   %s\n" "$pid" "$name" \
      "$(gib $((rss*1024)))" "$(gib $((pss*1024)))" "$(gib $((panon*1024)))" "$(gib $((pfile*1024)))" "$(gib $((pshm*1024)))" "$(gib $((locked*1024)))" "$(gib $((${vmlck:-0}*1024)))" "$cmd"
    total_pss=$((total_pss+pss)); total_anon=$((total_anon+panon)); total_shm=$((total_shm+pshm)); total_file=$((total_file+pfile))
    for fd in /proc/$pid/fd/*; do
      tgt=$(readlink "$fd" 2>/dev/null) || continue
      case "$tgt" in *memfd:*)
        read -r apparent blocks < <(stat -L -c '%s %b %B' "$fd" 2>/dev/null | awk '{print $1, $2*$3}')
        [ -n "${apparent:-}" ] && printf "memfd pid=%-7s fd=%-4s %s apparent=%8s allocated=%8s GiB\n" "$pid" "$(basename "$fd")" "$tgt" "$(gib "$apparent")" "$(gib "$blocks")" ;;
      esac
    done
  done
done
printf "process-sum pss=%s GiB (anon %s, file %s, shmem %s)\n" "$(gib $((total_pss*1024)))" "$(gib $((total_anon*1024)))" "$(gib $((total_file*1024)))" "$(gib $((total_shm*1024)))"
cache_total=0
if command -v fincore >/dev/null 2>&1; then
  files=("$@")
  for f in "${files[@]}"; do
    [ -r "$f" ] || continue
    res=$(fincore -b -n -o RES "$f" 2>/dev/null | awk '{s+=$1} END{print s+0}')
    printf "pagecache %-70s resident=%8s GiB of %8s GiB\n" "$(basename "$f")" "$(gib "$res")" "$(gib "$(stat -c %s "$f")")"
    cache_total=$((cache_total+res))
  done
else
  echo "pagecache fincore not installed"
fi
avail=$(awk '/^MemAvailable:/{print $2*1024}' /proc/meminfo)
printf "model stack-pss=%s GiB  model-file-page-cache=%s GiB  MemAvailable=%s GiB\n" "$(gib $((total_pss*1024)))" "$(gib "$cache_total")" "$(gib "$avail")"
