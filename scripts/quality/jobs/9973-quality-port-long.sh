set -uo pipefail
# Quality gate job 8: the port's logits after the 16,000-token prompt at prefill chunks 8192 and 2048 (static tier), windows traced.
source ~/work/gpu-runs/quality/q-common.sh
mem_ok 60 || { echo "abort: MemAvailable < 60 GiB"; exit 3; }
header; sha256sum $BIN
port_long PL-c8192 $PORT_TIER LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=0 LELEKA_ORIGINAL_SERVE_SEED=off LELEKA_ORIGINAL_SERVE_CAPACITY=8192
port_long PL-c2048 $PORT_TIER LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=0 LELEKA_ORIGINAL_SERVE_SEED=off LELEKA_ORIGINAL_SERVE_CAPACITY=2048
date -u +%FT%TZ
