set -uo pipefail
# Quality gate: phase 2 of the retrieval check, only queued when the port's answer differs from the Original's (see 9964/9966): the Original reads
# prompt + the first K<=100 answer tokens (ret2.txt written by 9964): batched prompt (--turn-token = the prompt's last token), the answer through the
# verify windows, top-16 logprobs per row (STRATA_LOGPOS).
source ~/work/gpu-runs/quality/q-common.sh
mem_ok 60 || { echo "abort: MemAvailable < 60 GiB"; exit 3; }
header
L=$G/long-180k
T=$(python3 -c "print(open('$L/prompt100000.ids').read().strip().split(',')[-1])")
COMMON="--prefill 8192 --max-context 262144 --kv-resident 20480 --prompt-cache 1 --prompt-cache-root 0 --prompt-cache-every 0 --turn-token $T --short-read 128 --expert-cache 2048 --expert-cache-per-layer --adapt-every 0"
orig_serve RET-orig-read $Q/ret2.txt $COMMON $(kar_args)
date -u +%FT%TZ
