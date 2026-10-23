set -uo pipefail
# Quality gate job: the port teacher-forced along the Original's pass-0 tokens (pass 0) and free (pass 1), top-16 logprobs per window row.
# P1 static tier, prompt-routing seed OFF (the plain profile start; the Original's R1 configuration family);
# P5 static tier, seed ON (LELEKA_ORIGINAL_SERVE_SEED default since 6b94e7c).
source ~/work/gpu-runs/quality/q-common.sh
mem_ok 60 || { echo "abort: MemAvailable < 60 GiB"; exit 3; }
header; sha256sum $BIN
port_run P1-static $PORT_TIER LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=0 LELEKA_ORIGINAL_SERVE_SEED=off
port_run P5-static-seed $PORT_TIER LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=0 LELEKA_ORIGINAL_SERVE_SEED=on
date -u +%FT%TZ
