set -uo pipefail
# Quality gate job 2: the Original's own run-to-run / configuration envelope. R3: verify window width (--spec 2 instead of 4);
# R4: the adaptive VRAM tier (default; placement follows copy timing, so repeated reads of the same path may differ).
source ~/work/gpu-runs/quality/q-common.sh
mem_ok 60 || { echo "abort: MemAvailable < 60 GiB"; exit 3; }
header
COMMON="--prefill 2048 --max-context 4096 --short-read 4096 --prompt-cache 0"
REPEAT=O0:pcie_frac=0.55,O1:pcie_frac=0.55,O2:pcie_frac=0.55,O3:pcie_frac=0.55,O4:pcie_frac=0.55,O5:pcie_frac=0.55
orig_run R3-spec2 $ALL17 6 spec_min_p=0.5 $COMMON $(kar_args) --spec 2 --expert-cache 2048 --expert-cache-per-layer --adapt-every 0
orig_run R4-adaptive $ALL17,$REPEAT,$REPEAT 6 spec_min_p=0.5 $COMMON $(kar_args) --expert-cache 2048 --expert-cache-per-layer
date -u +%FT%TZ
