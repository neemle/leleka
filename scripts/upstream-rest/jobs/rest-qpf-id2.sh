set -uo pipefail
# claude/upstream-rest step (a), gate I: QSA prefix-copy overlap (LELEKA_PREFILL_QSA_PREFETCH, arm P) and the GDN state pool (LELEKA_PREFILL_GDN_POOL, arm G; MoE span cache LELEKA_PREFILL_MOE_SPAN_CACHE, arm M; all three, arm ALL) must be bit identical: same final residual hash per prefill chunk and same top-16 rows.
# Arms: B off, P on, B2 off again (run-to-run control), on the 256k-class capture night5-long-256k and on the smaller 945-codex-crm capture.
export BIN=$HOME/work/leleka-rest/bin/rt-qpf3
source ~/work/ttft-jobs/ttft-common.sh
avail=$(awk "/MemAvailable/{print int(\$2/1048576)}" /proc/meminfo); echo "MemAvailable GiB: $avail"; [ "$avail" -ge 60 ] || { echo abort; exit 3; }
export LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=0 LELEKA_ORIGINAL_SERVE_SEED=off LELEKA_ORIGINAL_SERVE_CPU_WORKERS=1 LELEKA_SPEC=4 LELEKA_SPEC_SUFFIX=0 LELEKA_CHAIN=all
ARMS="B=reply@2048!orig!fast!nocluster!noqpf!nogpool!nomspan,P=reply@2048!orig!fast!nocluster!qpf!nogpool!nomspan,G=reply@2048!orig!fast!nocluster!noqpf!gpool!nomspan,M=reply@2048!orig!fast!nocluster!noqpf!nogpool!mspan,ALL=reply@2048!orig!fast!nocluster!qpf!gpool!mspan,B2=reply@2048!orig!fast!nocluster!noqpf!nogpool!nomspan"
for cap in 945-codex-crm night5-long-256k; do
  label=rest-qpf-id2-$cap
  run_ttft $label original_serve_replay::original_serve_replay_smoke LELEKA_REPLAY_DIR=$CAP/$cap LELEKA_PREFIX_TRACE=1 LELEKA_TRACE_PREFILL_R=1 LELEKA_TRACE_LOGPROBS=16 LELEKA_REPLAY_MAX_NEW=48 LELEKA_REPLAY_FORCE=1 LELEKA_REPLAY_ARMS=$ARMS
  F=$HOME/work/leleka-ttft-runs/$label.full
  for x in P G M ALL B2; do python3 $HOME/work/leleka-rest/scripts/cmp_rhash.py $F B $x | tail -1; done
  python3 $HOME/work/leleka-rest/scripts/q_tail_gate.py $F $CAP/$cap 2>&1 | tail -20
  grep -E "PREFILL-PROFILE|PREFILL-COPY" $F | tail -6 | cut -c1-400
done
date -u +%FT%TZ
