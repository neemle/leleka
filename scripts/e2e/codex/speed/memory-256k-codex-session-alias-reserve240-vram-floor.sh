#!/usr/bin/env bash
# RETRY 2026-11-12 of the reserve-130 run (min free 212 MiB, 12,432 slots, FAILED the 315 floor): reserve 240 (+110 MiB, about -60 slots, so about 322 MiB expected). Pass: min free >= 315 MiB, 0 OOM/CudaExecution, 3 accepted.
# HOLDER JOB. 256k safety check of the slot lever PS (docs/experiments/vram-hit-share-gap.md experiment 1; ledger H4): the real Codex CLI at ~220-240k context (pad) through
# `leleka up` of the release package of main 02c784249 with LELEKA_PROMPT_EMBED_ALIAS=1 + LELEKA_ORIGINAL_SERVE_DECODE_RESERVE_MIB=240 (expect about 12,370 slots), arm reply, task fixbug-ledger, 3 repeats.
# Pass criteria (memory owner, 2026-11-11): minimum free VRAM by 100 ms nvidia-smi sampling over the WHOLE job >= 315 MiB (vanilla's own floor), 0 request failures / CudaExecution / OOM, 3 repeats.
# Output: $QC_RUN/vram-free.csv (memory.free MiB per 100 ms), $QC_RUN/vram-floor.txt (summary), the q245 cell dirs. Model-free of any lossy default; the profile of the package is main's as of 02c784249.
export QC_MODE=ours QC_ARMS=reply QC_TASKS=fixbug-ledger QC_REPS="1 2 3"
export QC_TARBALL=/data/leleka-e2e/prefill-latency/release-s20/leleka-0.1.0-02c784249a7e-linux-x86_64.tar.xz
export QC_RUN=/data/leleka-e2e/quality-245k/runs/memory-256k-codex-session-alias-reserve240-vram-floor
export LELEKA_PROMPT_EMBED_ALIAS=1 LELEKA_ORIGINAL_SERVE_DECODE_RESERVE_MIB=240
echo "254ea79f2c38dd9c05977ce3233d2da5267eb1fec52de548f8f734003d40b064  $QC_TARBALL" | sha256sum --quiet -c || { echo "release package sha256 differs"; exit 3; }
mkdir -p "$QC_RUN"
nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -lms 100 >"$QC_RUN/vram-free.csv" 2>/dev/null &
SAMPLER=$!
bash /data/leleka-e2e/quality-245k/tools/q245_codex_job.sh; rc=$?
kill $SAMPLER 2>/dev/null
{
  echo "q245 job rc=$rc"
  echo "samples: $(wc -l <"$QC_RUN/vram-free.csv"); minimum free VRAM MiB: $(sort -n "$QC_RUN/vram-free.csv" | head -1) (pass >= 315)"
  echo "samples below 315 MiB: $(awk '$1<315' "$QC_RUN/vram-free.csv" | wc -l)"
  grep -a -h -o "expert cache [0-9]* slots" "$QC_RUN"/*/stack/engine.log 2>/dev/null | sort | uniq -c
  echo "expert cache lines (N slots ... filled) and VRAM-free lines of the engine log:"; grep -a -h -E "expert cache [0-9]+ slots|free after|MiB free|vram free" "$QC_RUN"/*/stack/engine.log "$QC_RUN"/*/stack/up-foreground.txt 2>/dev/null | cut -c1-300 | sort | uniq -c | head -20
  echo "failures in the engine log (OOM/CudaExecution/refused):"; grep -a -h -i -c "out of memory\|CudaExecution\|GraphOutOfMemory\|refus" "$QC_RUN"/*/stack/engine.log 2>/dev/null
  grep -a -h "accepted=" "$QC_RUN"/job.log 2>/dev/null | tail -6
} | tee "$QC_RUN/vram-floor.txt"
exit $rc
