set -uo pipefail
# Quality gate job 5: R1's configuration with the numerics-orig build of the Original (diagnostic dump patches compiled in,
# unused here): the same teacher-forced reads must reproduce R1 (stra169-ladder build) row for row.
source ~/work/gpu-runs/quality/q-common.sh
mem_ok 60 || { echo "abort: MemAvailable < 60 GiB"; exit 3; }
header
export ORIG_BIN=$HOME/work/numerics-orig/build/strata; sha256sum $ORIG_BIN
COMMON="--prefill 2048 --max-context 4096 --short-read 4096 --prompt-cache 0"
orig_run R6-numbin O0,O1,O2,O3,O4,O5,S0,S2,S3 0 "" $COMMON $(kar_args) --expert-cache 2048 --expert-cache-per-layer --adapt-every 0
date -u +%FT%TZ
