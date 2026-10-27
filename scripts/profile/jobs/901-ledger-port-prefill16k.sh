# claude/ledger: CUPTI kernel timeline of ONE 16000-token prefill (chunks 8192 + 7807) of the PORT (rt-base = head 7330ddb), second pass of
# each process (pass 0 pays the one-time finite admission). A: tier off, B: expert tier on, C: tier off WITHOUT the tracer (overhead A/B).
source ~/work/ledger/ledger-common.sh
mem_ok 30 || { echo "abort: MemAvailable < 30 GiB"; exit 3; }
header
port_long port-16k-off 16000 2 PREFILL-PROFILE 2 9 
port_long port-16k-on 16000 2 PREFILL-PROFILE 2 9 $PORT_TIER
port_long port-16k-off-plain 16000 2 PREFILL-PROFILE 0 9
date -u +%FT%TZ
