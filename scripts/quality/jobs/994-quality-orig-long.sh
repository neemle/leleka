set -uo pipefail
# Quality gate job 4: the Original's own logits after the 16,000-token prompt (prefill-708/prompt16000.ids) at --prefill 8192 and
# 2048. The request is the prompt plus the three tokens 271,248068,198; --turn-token is the prompt's last token (369), so the
# prompt is read batched up to the last prompt token and only the final rows go through the verify windows, where STRATA_LOGPOS
# logs them: rows 15999..16001 predict generated tokens 0..2 (position 16001 is the near tie). Read twice (second: restored checkpoint).
source ~/work/gpu-runs/quality/q-common.sh
mem_ok 60 || { echo "abort: MemAvailable < 60 GiB"; exit 3; }
header
LONG="--max-context 20480 --kv-resident 20480 --turn-token $(cat $Q/L16.turn) --prompt-cache 1 --prompt-cache-root 0 --prompt-cache-every 0"
orig_run L-c8192 L16,L16 0 "" --prefill 8192 $LONG $(kar_args) --expert-cache 2048 --expert-cache-per-layer --adapt-every 0
orig_run L-c2048 L16,L16 0 "" --prefill 2048 $LONG $(kar_args) --expert-cache 2048 --expert-cache-per-layer --adapt-every 0
date -u +%FT%TZ
