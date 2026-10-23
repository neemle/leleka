set -uo pipefail
# Quality gate (docs/quality-gate.md), job 1: the unmodified Original, teacher-forced reads of 17 token paths (the Original's
# own pass 0 and 1, the port's static and adaptive paths) through the verify windows, top-16 logprobs per row (STRATA_LOGPOS),
# then six free 128-token requests. Arm R1 = the port's configuration (spec 4 + suffix 3, 2048 per-layer slots from the
# placeholder profile, pcie 0.55, int8 KV, KAR PLE L2) with the tier STATIC (placement independent of copy timing); the last
# six reads repeat O0..O5 in the same process (within-process determinism). Arm R2 = a near-empty VRAM tier (2 slots per layer).
source ~/work/gpu-runs/quality/q-common.sh
mem_ok 60 || { echo "abort: MemAvailable < 60 GiB"; exit 3; }
header; sha256sum $ORIG_BIN
COMMON="--prefill 2048 --max-context 4096 --short-read 4096 --prompt-cache 0"
REPEAT=O0:pcie_frac=0.55,O1:pcie_frac=0.55,O2:pcie_frac=0.55,O3:pcie_frac=0.55,O4:pcie_frac=0.55,O5:pcie_frac=0.55
PCIE0=O0:pcie_frac=0,O1:pcie_frac=0,O2:pcie_frac=0,O3:pcie_frac=0,O4:pcie_frac=0,O5:pcie_frac=0
orig_run R1-static $ALL17,$REPEAT,$PCIE0 6 spec_min_p=0.5 $COMMON $(kar_args) --expert-cache 2048 --expert-cache-per-layer --adapt-every 0
orig_run R2-nearcpu $ALL17 6 spec_min_p=0.5 $COMMON $(kar_args) --expert-cache 96 --expert-cache-per-layer --adapt-every 0
date -u +%FT%TZ
