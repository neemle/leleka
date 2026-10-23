#!/usr/bin/env bash
# status_writer.sh OUT_DIR STATUS_FILE [INTERVAL_S] : one line per interval about a running session (test tooling).
out=$1; status=$2; every=${3:-60}
t0=$(date +%s)
echo "# $(date -u +%FT%TZ) session $(basename "$out") started" >>"$status"
while :; do
  sleep "$every"
  log="$out/strata-next.log"
  n=$(grep -c 'generation done:' "$log" 2>/dev/null)
  last=$(grep 'generation done:' "$log" 2>/dev/null | tail -1)
  ctx=$(echo "$last" | sed -n 's/.*prompt_tokens=\([0-9]*\).*/\1/p')
  reused=$(echo "$last" | sed -n 's/.*reused=\([0-9]*\).*/\1/p')
  gen=$(echo "$last" | sed -n 's/.* generated=\([0-9]*\).*/\1/p')
  pms=$(echo "$last" | sed -n 's/.*prompt_ms=\([0-9.]*\).*/\1/p')
  dms=$(echo "$last" | sed -n 's/.*decode_ms=\([0-9.]*\).*/\1/p')
  rate=$(awk -v g="${gen:-0}" -v d="${dms:-0}" 'BEGIN{ if (d>50 && g>1) printf "%.1f", (g-1)*1000/d; else printf "-" }')
  fails=$(grep -c 'generation failed:' "$log" 2>/dev/null)
  cerr=$(grep -c '"type":"error"\|turn.failed' "$out/codex-events.jsonl" 2>/dev/null)
  cevents=$(wc -l < "$out/codex-events.jsonl" 2>/dev/null)
  mem=$(awk 'END{print $3" MiB inference-rss, gpu "$8" MiB, avail "$9" MiB"}' <(grep -P '\tinference\t' "$out/env.tsv" 2>/dev/null | tail -1))
  echo "$(date -u +%T) elapsed=$(( $(date +%s) - t0 ))s requests=$n last_ctx=${ctx:-?} reused=${reused:-?} last_ttft=$(awk -v p="${pms:-0}" 'BEGIN{printf "%.2fs", p/1000}') last_decode=${rate}tok/s gen_failed=$fails codex_events=${cevents:-0} codex_errors=${cerr:-0} $mem" >>"$status"
done
