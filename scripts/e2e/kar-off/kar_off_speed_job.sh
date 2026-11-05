#!/usr/bin/env bash
# KAR on / off speed A/B (docs/experiments/kar-off-ab-5090.md). Payload of a holder-free window (kar_off_window.sh), NOT a holder job.
# The SAME recorded Codex prompts (the VANL cells nestng-crm-r2 and ttt-r3 of the codex-compare run, 59 requests, 10-120k tokens) are replayed through each arm's service by replay_fwd.py,
# one request at a time, temperature 0; the vanilla `encrypted_content` is stripped by the tool. One stack start per pass; the arms are interleaved (KO_ORDER, default a balanced
# K G G K K G = three passes of each arm, every arm first, second and last in turn). Speed per request is the stack's own record (engine.log `ev:request`: prefill / decode ms,
# tokens, speculative rounds), cut by kar_off_speed.py.
#   KO_ORDER  space separated arms (kar|gguf), default "kar gguf gguf kar kar gguf"   KO_OUT  result dir (default $K/runs/speed)   KO_CELLS  recorded cells   KO_MAX  requests per cell (0 = all)
set -uo pipefail
. /data/leleka-e2e/kar-off-ab/tools/kar_off_common.sh
OUT=${KO_OUT:-$K/runs/speed}
ORDER=${KO_ORDER:-"kar gguf gguf kar kar gguf"}
CELLS=${KO_CELLS:-"$CMP/runs/main/VANL/nestng-crm-r2 $CMP/runs/main/VANL/ttt-r3"}
MAXR=${KO_MAX:-0}
mkdir -p "$OUT"
exec > >(tee -a "$OUT/job-$(date -u +%H%M%S).log") 2>&1
KO_SUP_PID=; KO_SAMPLER_PID=
cleanup() { ko_sampler_stop; ko_stop; ko_release; ko_note "speed job ended: $OUT"; }
trap cleanup EXIT
# measurement inputs: the recorded requests and the replay tool are frozen and digest-checked
( cd / && sha256sum --quiet -c "$K/inputs.sha256" ) || { echo "measurement inputs differ from inputs.sha256"; exit 3; }
ko_guard "$OUT" || exit $?
ko_note "speed job started: order [$ORDER] cells [$CELLS] out $OUT"
{ date -u +%FT%TZ; uname -r; nvidia-smi --query-gpu=name,driver_version,power.limit --format=csv,noheader; free -g | sed -n 2p; uptime; sha256sum "$PKG"/bin/*; cat "$K/pkg.sha256" | head -0; } >"$OUT/host.txt"
for arm in kar gguf; do ko_prepare "$arm" || { echo "cannot prepare arm $arm"; exit 6; }; done
declare -A seen=()
pass=0
for arm in $ORDER; do
  pass=$((pass + 1)); seen[$arm]=$(( ${seen[$arm]:-0} + 1 ))
  D=$OUT/$arm-p${seen[$arm]}
  if [ -s "$D/replay.jsonl" ] && [ -f "$D/DONE" ]; then ko_log "$D already done: skipped"; continue; fi
  rm -rf "$D"; mkdir -p "$D"
  echo "$pass" >"$D/order.txt"
  ko_log "pass $pass: arm $arm -> $D"
  { echo "before start:"; grep -E '^(MemTotal|MemAvailable|Cached|Shmem):' /proc/meminfo; } >"$D/mem-before.txt"
  ko_sampler "$D/host.tsv"
  if ! ko_start "$arm" "$D"; then ko_sampler_stop; ko_stop; continue; fi
  if [ "$arm" = gguf ]; then
    # vanilla runs `--ple-io ram`: the 28.8 GB table is RAM-resident. Make the page cache hold it before the first request (a sequential read, no write), and say how much of it is resident.
    fincore -b -o RES,SIZE "$SHARD1" >"$D/fincore-shard1-before.txt" 2>&1
    t1=$(date +%s); cat "$SHARD1" >/dev/null; echo "prewarm cat shard1: $(( $(date +%s) - t1 )) s" >"$D/prewarm.txt"
    fincore -b -o RES,SIZE "$SHARD1" >"$D/fincore-shard1-after.txt" 2>&1
  fi
  { echo "after ready:"; grep -E '^(MemTotal|MemAvailable|Cached|Shmem):' /proc/meminfo; } >"$D/mem-ready.txt"
  rd0=$(awk '$3=="nvme0n1"{print $6}' /proc/diskstats)
  args=(); for c in $CELLS; do args+=(--cell "$c"); done
  python3 -I "$K/tools/replay_fwd.py" "${args[@]}" --url http://127.0.0.1:8081 --model qwen-iq3 --key-file "$(ko_state "$arm")/api-key" --out "$D/replay.jsonl" --max-requests "$MAXR" >"$D/replay.out" 2>&1
  rc=$?
  echo "nvme sectors read during the replay: $(( $(awk '$3=="nvme0n1"{print $6}' /proc/diskstats) - rd0 ))" >"$D/nvme-read.txt"
  ko_log "replay rc=$rc $(wc -l <"$D/replay.jsonl") requests; $(cat "$D/nvme-read.txt")"
  if [ "$arm" = gguf ]; then fincore -b -o RES,SIZE "$SHARD1" >"$D/fincore-shard1-end.txt" 2>&1; fi
  cp "$(ko_state "$arm")/logs/engine.log" "$D/engine.log" 2>/dev/null; cp "$(ko_state "$arm")/logs/requests.log" "$D/requests.log" 2>/dev/null
  ko_sampler_stop; ko_stop
  echo "rc=$rc" >"$D/DONE"
done
ko_log "done"
