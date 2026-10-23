# claude/ledger: CUPTI timeline of the whole 180k-token prefill of the PORT (22 chunks), tier on (the job 915 configuration), trace from the start of the request.
source ~/work/ledger/ledger-common.sh
mem_ok 30 || { echo "abort: MemAvailable < 30 GiB"; exit 3; }
header
port_long port-180k 180000 1 "long-smoke prompt tokens" 1 150 $PORT_TIER
date -u +%FT%TZ
