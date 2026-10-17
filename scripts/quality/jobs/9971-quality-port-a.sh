set -uo pipefail
# Quality gate job 6: the port teacher-forced along the Original's pass-0 tokens (pass 0) and free (pass 1), top-16 logprobs per window row:
# P1 static tier (the Original's R1 configuration), P2 adaptive tier.
source ~/work/gpu-runs/quality/q-common.sh
mem_ok 60 || { echo "abort: MemAvailable < 60 GiB"; exit 3; }
header; sha256sum $BIN
port_run P1-static $PORT_TIER LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=0
port_run P2-adaptive $PORT_TIER
date -u +%FT%TZ
