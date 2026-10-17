set -uo pipefail
# Quality gate job: symmetric KAR-level-2 vs GGUF PLE comparison in the Original. Each variant's own free greedy paths (K0..K4 = KAR run R1,
# G0..G4 = GGUF run R5) are read under both PLE sources, so neither source is favoured by the tokens it produced itself.
source ~/work/gpu-runs/quality/q-common.sh
mem_ok 60 || { echo "abort: MemAvailable < 60 GiB"; exit 3; }
header
COMMON="--prefill 2048 --max-context 4096 --short-read 4096 --prompt-cache 0"
READS=K0,K1,K2,K3,K4,G0,G1,G2,G3,G4
orig_run R7-kar $READS 0 "" $COMMON $(kar_args) --expert-cache 2048 --expert-cache-per-layer --adapt-every 0
orig_run R7-gguf $READS 0 "" $COMMON --expert-cache 2048 --expert-cache-per-layer --adapt-every 0
date -u +%FT%TZ
