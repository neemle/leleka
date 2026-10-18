set -uo pipefail
# Quality gate job: P3 = VRAM tier off (all routed experts on the CPU pool: the dense path in isolation), P4 = static tier, seed off,
# --pcie-frac 0 (a different expert placement path).
source ~/work/gpu-runs/quality/q-common.sh
mem_ok 60 || { echo "abort: MemAvailable < 60 GiB"; exit 3; }
header; sha256sum $BIN
port_run P3-tieroff
port_run P4-static-pcie0 $PORT_TIER LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=0 LELEKA_ORIGINAL_SERVE_SEED=off LELEKA_ORIGINAL_SERVE_PCIE_FRAC=0
date -u +%FT%TZ
