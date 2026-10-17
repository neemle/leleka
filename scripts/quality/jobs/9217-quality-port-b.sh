set -uo pipefail
# Quality gate job: P2 adaptive tier, seed off; P6 adaptive tier + seed ON (the new default configuration).
source ~/work/gpu-runs/quality/q-common.sh
mem_ok 60 || { echo "abort: MemAvailable < 60 GiB"; exit 3; }
header; sha256sum $BIN
port_run P2-adaptive $PORT_TIER LELEKA_ORIGINAL_SERVE_SEED=off
port_run P6-adaptive-seed $PORT_TIER LELEKA_ORIGINAL_SERVE_SEED=on
date -u +%FT%TZ
