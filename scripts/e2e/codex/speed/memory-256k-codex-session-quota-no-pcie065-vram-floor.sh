#!/usr/bin/env bash
# HOLDER JOB. 256k VRAM/OOM floor of the host/tier candidate of hex-finish: EXPERT_PER_LAYER=no (global rank fill, +62 slots: 12,254 against 12,192) + LELEKA_ORIGINAL_SERVE_PCIE_FRAC=0.65,
# NO alias, NO decode-reserve change (the 256k run of alias + reserve 130 reached only 212 MiB free: memory-256k-codex-session-alias-reserve130-vram-floor).
# EXPERT_PER_LAYER goes into a per-arm profile (the built-in profile overrides the shell env, pkg-s14+); PCIE_FRAC is not in the profile, so the env works.
# Release package 02c784249, Codex fixbug-ledger x3 (177-228k input tokens), memory.free sampled every 100 ms. Pass: min free >= 315 MiB, no OOM/CudaExecution/refused, 3 accepted.
export QC_MODE=ours QC_ARMS=reply QC_TASKS=fixbug-ledger QC_REPS="1 2 3"
export QC_TARBALL=/data/leleka-e2e/prefill-latency/release-s20/leleka-0.1.0-02c784249a7e-linux-x86_64.tar.xz
export QC_RUN=/data/leleka-e2e/quality-245k/runs/memory-256k-codex-session-quota-no-pcie065-vram-floor
export QC_ARM_PROFILE_SET="LELEKA_ORIGINAL_SERVE_EXPERT_PER_LAYER=no"
export LELEKA_ORIGINAL_SERVE_PCIE_FRAC=0.65
echo "254ea79f2c38dd9c05977ce3233d2da5267eb1fec52de548f8f734003d40b064  $QC_TARBALL" | sha256sum --quiet -c || { echo "release package sha256 differs"; exit 3; }
mkdir -p "$QC_RUN"
nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -lms 100 >"$QC_RUN/vram-free.csv" 2>/dev/null & SAMPLER=$!
bash /data/leleka-e2e/spd-gap/tools/q245_codex_job_armprofile.sh; rc=$?
kill $SAMPLER 2>/dev/null
{
  echo "q245 job rc=$rc"
  echo "samples: $(wc -l <"$QC_RUN/vram-free.csv"); minimum free VRAM MiB: $(sort -n "$QC_RUN/vram-free.csv" | head -1) (pass >= 315)"
  echo "samples below 315 MiB: $(awk '$1<315' "$QC_RUN/vram-free.csv" | wc -l)"
  echo "expert cache lines (N slots ... filled) and VRAM-free lines of the engine log:"; grep -a -h -E "expert cache [0-9]+ slots|free after|MiB free|vram free" "$QC_RUN"/*/stack/engine.log "$QC_RUN"/*/stack/up-foreground.txt 2>/dev/null | cut -c1-300 | sort | uniq -c | head -20
  echo "effective profile keys:"; grep -a -h "engine environment" "$QC_RUN"/*/stack/up-foreground.txt | cut -c1-600
  echo "failures in the engine log (OOM/CudaExecution/refused):"; grep -a -h -i -c "out of memory\|CudaExecution\|GraphOutOfMemory\|refus" "$QC_RUN"/*/stack/engine.log 2>/dev/null
  grep -a -h "accepted=" "$QC_RUN"/job.log 2>/dev/null | tail -6
} | tee "$QC_RUN/vram-floor.txt"
exit $rc
