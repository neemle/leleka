# claude/ledger for prefill-overlap: CUPTI trace of the merged head in stream mode (defaults: expert stream at chunk 8192, issuer depth 2, aligned supersets),
# 16000-token prompt, tier off, pass 2 traced; second process the same with the tier on. Untraced pass-2 times are in the log lines.
source ~/work/ledger/ledger-common.sh
mem_ok 30 || { echo "abort: MemAvailable < 30 GiB"; exit 3; }
export BIN=$HOME/work/leleka-overlap/ov_tests_Q
header
port_long stream-16k-off 16000 2 PREFILL-PROFILE 2 9 X=1
port_long stream-16k-on 16000 2 PREFILL-PROFILE 2 9 $PORT_TIER
date -u +%FT%TZ
