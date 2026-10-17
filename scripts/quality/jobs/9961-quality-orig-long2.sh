set -uo pipefail
# Quality gate job: the Original's logits after the 16,000-token prompt at prefill chunks 4096 and 6144 (job 994 did 8192 and 2048),
# same teacher-forced method (see 994).
source ~/work/gpu-runs/quality/q-common.sh
mem_ok 60 || { echo "abort: MemAvailable < 60 GiB"; exit 3; }
header
LONG="--max-context 20480 --kv-resident 20480 --turn-token $(cat $Q/L16.turn) --prompt-cache 1 --prompt-cache-root 0 --prompt-cache-every 0"
orig_run L-c4096 L16 0 "" --prefill 4096 $LONG $(kar_args) --expert-cache 2048 --expert-cache-per-layer --adapt-every 0
orig_run L-c6144 L16 0 "" --prefill 6144 $LONG $(kar_args) --expert-cache 2048 --expert-cache-per-layer --adapt-every 0
date -u +%FT%TZ
