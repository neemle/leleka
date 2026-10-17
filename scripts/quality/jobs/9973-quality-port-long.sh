set -uo pipefail
# Quality gate job 8: the port's logits after the 16,000-token prompt at prefill chunks 8192, 2048, 4096 and 6144 (static tier), windows traced.
source ~/work/gpu-runs/quality/q-common.sh
mem_ok 60 || { echo "abort: MemAvailable < 60 GiB"; exit 3; }
header; sha256sum $BIN
port_long PL-c8192 $PORT_TIER LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=0 LELEKA_ORIGINAL_SERVE_CAPACITY=8192
port_long PL-c2048 $PORT_TIER LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=0 LELEKA_ORIGINAL_SERVE_CAPACITY=2048
port_long PL-c4096 $PORT_TIER LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=0 LELEKA_ORIGINAL_SERVE_CAPACITY=4096
port_long PL-c6144 $PORT_TIER LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=0 LELEKA_ORIGINAL_SERVE_CAPACITY=6144
date -u +%FT%TZ
