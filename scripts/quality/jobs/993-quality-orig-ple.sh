set -uo pipefail
# Quality gate job 3: R5 = the Original with the GGUF PLE source instead of KAR level 2 (the context for the KAR model-quality
# status of docs/model-assets.md); F1 = the Original's default prompt flow (batched prompt read, short-read 64) free-running the
# corpus at three speculation draft floors (spec_min_p 0.5 = the 809 configuration, 0, 0.8), tier static.
source ~/work/gpu-runs/quality/q-common.sh
mem_ok 60 || { echo "abort: MemAvailable < 60 GiB"; exit 3; }
header
COMMON="--prefill 2048 --max-context 4096 --prompt-cache 0"
orig_run R5-gguf $ALL17 6 spec_min_p=0.5 $COMMON --short-read 4096 --expert-cache 2048 --expert-cache-per-layer --adapt-every 0
orig_run F1-default "" 6 "spec_min_p=0.5/spec_min_p=0/spec_min_p=0.8" $COMMON $(kar_args) --expert-cache 2048 --expert-cache-per-layer --adapt-every 0
date -u +%FT%TZ
