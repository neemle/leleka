set -uo pipefail
# continuation of rest-qpf-256k (its third stack failed to open: HostAllocation, so every process here holds two arms): rep 2 (A2 B2) and attribution (P G; M B3), then the hash comparison of
# all arms against B1 over the concatenated logs. Same environment as rest-qpf-256k.
export BIN=$HOME/work/leleka-rest/bin/rt-qpf3
source ~/work/ttft-jobs/ttft-common.sh
export LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS=auto LELEKA_CHAIN=all
export LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=0 LELEKA_ORIGINAL_SERVE_SEED=off LELEKA_ORIGINAL_SERVE_CPU_WORKERS=1 LELEKA_SPEC=4 LELEKA_SPEC_SUFFIX=0
s="reply@8192/8192!orig!fast!nocluster!store"
OFF="!noqpf!nogpool!nomspan"; ON="!qpf!gpool!mspan"
run() { # label arms
  avail=$(awk "/MemAvailable/{print int(\$2/1048576)}" /proc/meminfo); echo "MemAvailable GiB: $avail"
  run_ttft $1 original_serve_replay::original_serve_replay_smoke LELEKA_REPLAY_DIR=$CAP/night5-long-256k LELEKA_PREFIX_TRACE=1 LELEKA_REPLAY_PREFIX_MIB=6000 LELEKA_TRACE_PREFILL_R=1 LELEKA_TRACE_LOGPROBS=16 LELEKA_REPLAY_MAX_NEW=48 LELEKA_REPLAY_FORCE=1 LELEKA_REPLAY_ARMS=$2
}
R=$HOME/work/leleka-ttft-runs
run rest-qpf-256k-r2 "A2=$s$ON,B2=$s$OFF"
run rest-qpf-256k-r3 "P=$s!qpf!nogpool!nomspan,G=$s!noqpf!gpool!nomspan"
run rest-qpf-256k-r4 "M=$s!noqpf!nogpool!mspan,B3=$s$OFF"
cat $R/rest-qpf-256k.full $R/rest-qpf-256k-r2.full $R/rest-qpf-256k-r3.full $R/rest-qpf-256k-r4.full > $R/rest-qpf-256k-all.full
F=$R/rest-qpf-256k-all.full
for x in A1 A2 B2 P G M B3; do python3 $HOME/work/leleka-rest/scripts/cmp_rhash.py $F B1 $x | tail -1; done
python3 $HOME/work/leleka-rest/scripts/q_tail_gate.py $F $CAP/night5-long-256k 2>&1 | grep -a -E "arm pass|rows|VERDICT|flips" | head -60
python3 $HOME/work/leleka-rest/scripts/parse_replay.py $F
python3 $HOME/work/leleka-rest/scripts/arm_prof.py $F
date -u +%FT%TZ
