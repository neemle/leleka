#!/usr/bin/env bash
# Write the GPU-queue stubs of the KAR on / off study (run ON the server, after kar_off_install.sh) and append them to jobs/PRIORITY (a backup is made first):
#   kar_off_stubs.sh smoke|speed|codex|quality   [extra KEY=VALUE environment words for the payload]
# smoke    window, kar_off_speed_job.sh, order "gguf kar", 2 requests per cell: proves both stacks start, the replay runs and the numbers are readable (about 25 min)
# speed    window, kar_off_speed_job.sh, default balanced order (3 passes of each arm, all 59 requests)
# codex    window, kar_off_codex_job.sh, default balanced blocks (LELK and LELG, 3 repetitions of both tasks)
# quality  HOLDER job (inherits the sealed memfd; the GGUF arm needs none): teacher-forced logit comparison KAR against GGUF PLE, kar_off_quality_job.sh
set -euo pipefail
KIND=${1:?smoke|speed|codex|quality}; shift || true
J=$HOME/work/gpu-runs/holder2/jobs
K=/data/leleka-e2e/kar-off-ab
name=kar-off-$KIND
[ -e "$J/$name.sh" ] && { echo "$J/$name.sh exists"; exit 1; }
case $KIND in
  smoke)   payload=kar_off_speed_job.sh; env_words="KO_ORDER=\"gguf kar\" KO_MAX=2 KO_OUT=$K/runs/smoke";;
  smoke2)  payload=kar_off_speed_job.sh; env_words="KO_ORDER=\"gguf kar\" KO_MAX=2 KO_OUT=$K/runs/smoke2";;
  smoke3)  payload=kar_off_speed_job.sh; env_words="KO_ORDER=\"gguf\" KO_MAX=2 KO_OUT=$K/runs/smoke3";;
  smoke4)  payload=kar_off_speed_job.sh; env_words="KO_ORDER=\"gguf\" KO_MAX=2 KO_OUT=$K/runs/smoke4";;
  smoke5)  payload=kar_off_speed_job.sh; env_words="KO_ORDER=\"gguf\" KO_MAX=2 KO_OUT=$K/runs/smoke5";;
  speed)   payload=kar_off_speed_job.sh; env_words="KO_OUT=$K/runs/speed";;
  codex)   payload=kar_off_codex_job.sh; env_words="KO_OUT=$K/runs/codex";;
  quality) payload=kar_off_quality_job.sh; env_words="";;
  quality2) payload=kar_off_quality_job.sh; env_words="KQ_ARMS=gguf KQ_OUT=$K/runs/quality2";;
  *) echo "unknown kind"; exit 2;;
esac
if [ "${KIND%2}" = quality ]; then
  cat > "$J/$name.sh" <<EOF
#!/usr/bin/env bash
# kar-off-ab: teacher-forced KAR vs GGUF PLE logit comparison (holder job)
export $env_words $*
exec bash $K/tools/$payload
EOF
else
  cat > "$J/$name.sh" <<EOF
#!/usr/bin/env bash
# kar-off-ab: $KIND (holder-free window, $payload)
eval "exec \${LELEKA_STRA169_KAR_FD:-9}>&-"
touch "$J/STOP"
export $env_words $*
setsid nohup bash $K/tools/kar_off_window.sh $name $payload > $K/window-$name.launch 2>&1 < /dev/null &
echo "$name: window launched"
EOF
fi
cp -p "$J/PRIORITY" "$J/PRIORITY.bak-kar-off-$KIND"
echo "$name" >> "$J/PRIORITY"
echo "queued $name ($payload $env_words $*)"
