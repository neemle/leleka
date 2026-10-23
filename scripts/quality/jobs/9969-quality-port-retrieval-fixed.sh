set -uo pipefail
# Quality gate: the port's retrieval at 100k / 180k AFTER the stop-set fix (<|endoftext|> now stops like the Original's eos_ids {248044, 248046}):
# a free run (600 new tokens allowed; compare with RET-port-free of job 9966, which ran 600 tokens at 180k), then a run teacher-forced along the
# Original's answers (long-force/answer<N>.ids from job 9968), top-16 logprobs per window row.
source ~/work/gpu-runs/quality/q-common.sh
mem_ok 60 || { echo "abort: MemAvailable < 60 GiB"; exit 3; }
header; sha256sum $BIN
LONGENV="LELEKA_ORIGINAL_SERVE_LONG_TOKENS=100000,180000 LELEKA_ORIGINAL_SERVE_LONG_MAX_NEW=600 LELEKA_ORIGINAL_SERVE_MAX_CONTEXT=262144 LELEKA_ORIGINAL_SERVE_CAPACITY=8192"
port_long RET-port-fixed $PORT_TIER $LONGENV
port_long RET-port-forced $PORT_TIER $LONGENV LELEKA_ORIGINAL_SERVE_LONG_FORCE_DIR=$Q/long-force
date -u +%FT%TZ
