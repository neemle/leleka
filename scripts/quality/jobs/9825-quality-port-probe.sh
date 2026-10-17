set -uo pipefail
# Quality gate job 0: does the teacher-forcing hook work on the real model? Two corpus prompts (the JSON one that the Original stops at
# 90 tokens, and the 10-token one), pass 0 forced along the Original's pass-0 tokens, pass 1 free; static tier.
source ~/work/gpu-runs/quality/q-common.sh
mem_ok 60 || { echo "abort: MemAvailable < 60 GiB"; exit 3; }
header; sha256sum $BIN
P=$Q/probe; rm -rf $P; mkdir -p $P/force
sed -n '3p;6p' $G/prompts.txt > $P/prompts.txt
cp $Q/force/c2.truth $P/force/c0.truth; cp $Q/force/c5.truth $P/force/c1.truth
port_run P0-probe LELEKA_SMOKE_PROMPTS=$P/prompts.txt LELEKA_SMOKE_FORCE_DIR=$P/force $PORT_TIER LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=0
date -u +%FT%TZ
