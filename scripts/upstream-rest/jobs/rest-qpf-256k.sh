set -uo pipefail
# claude/upstream-rest idle-gap steps (a) QSA prefix-copy overlap (qpf), (b) GDN state pool (gpool), (c) MoE span cache (mspan): identity (R hash per chunk, top-16 rows) and paired timing on the 256k-class
# capture night5-long-256k at the production shape (chunk 8192, grid 8192, sized per-layer slots, teacher forced, decode capped at 48 tokens per request). B = all three off, A = all three on.
# order B1 A1 A2 B2 then the single switches P G M (attribution). Prefix cache fixed at 20000 MiB so every arm reuses the same checkpoints.
export BIN=$HOME/work/leleka-rest/bin/rt-qpf3
source ~/work/ttft-jobs/ttft-common.sh
avail=$(awk "/MemAvailable/{print int(\$2/1048576)}" /proc/meminfo); echo "MemAvailable GiB: $avail"; [ "$avail" -ge 60 ] || { echo abort; exit 3; }
export LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS=auto LELEKA_CHAIN=all
export LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=0 LELEKA_ORIGINAL_SERVE_SEED=off LELEKA_ORIGINAL_SERVE_CPU_WORKERS=1 LELEKA_SPEC=4 LELEKA_SPEC_SUFFIX=0
b="!orig!fast!nocluster!store!noqpf!nogpool!nomspan"; a="!orig!fast!nocluster!store!qpf!gpool!mspan"
ARMS="B1=reply@8192/8192$b,A1=reply@8192/8192$a,A2=reply@8192/8192$a,B2=reply@8192/8192$b"
ARMS="$ARMS,P=reply@8192/8192!orig!fast!nocluster!store!qpf!nogpool!nomspan,G=reply@8192/8192!orig!fast!nocluster!store!noqpf!gpool!nomspan,M=reply@8192/8192!orig!fast!nocluster!store!noqpf!nogpool!mspan"
label=rest-qpf-256k
run_ttft $label original_serve_replay::original_serve_replay_smoke LELEKA_REPLAY_DIR=$CAP/night5-long-256k LELEKA_PREFIX_TRACE=1 LELEKA_REPLAY_PREFIX_MIB=6000 LELEKA_TRACE_PREFILL_R=1 LELEKA_TRACE_LOGPROBS=16 LELEKA_REPLAY_MAX_NEW=48 LELEKA_REPLAY_FORCE=1 LELEKA_REPLAY_ARMS=$ARMS
F=$HOME/work/leleka-ttft-runs/$label.full
for x in A1 A2 B2 P G M; do python3 $HOME/work/leleka-rest/scripts/cmp_rhash.py $F B1 $x | tail -1; done
python3 $HOME/work/leleka-rest/scripts/q_tail_gate.py $F $CAP/night5-long-256k 2>&1 | tail -50
python3 $HOME/work/leleka-rest/scripts/parse_replay.py $F
python3 $HOME/work/leleka-rest/scripts/arm_prof.py $F
date -u +%FT%TZ
