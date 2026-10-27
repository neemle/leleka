# claude/ledger: QSA prompt guard grid (LELEKA_PREFILL_GUARD_GRID=64 = literal 64 blocks; default = full grid), aligned copies on in both arms, binary rt-ledger2 (all four guard launch sites).
# bit gate (FNV of R per chunk + greedy ids), a CUPTI trace of the new arm, timing ABAB untraced.
source ~/work/ledger/ledger-common.sh
mem_ok 30 || { echo "abort: MemAvailable < 30 GiB"; exit 3; }
export BIN=$LD/bin/rt-ledger2
header
port_long hash-G 16000 1 PREFILL-PROFILE 0 9 LELEKA_TRACE_PREFILL_R=1
port_long port-16k-G 16000 2 PREFILL-PROFILE 2 9 X=1
for r in 1 2; do
  port_long ab-G64-$r 16000 2 PREFILL-PROFILE 0 9 LELEKA_PREFILL_GUARD_GRID=64
  port_long ab-G-$r 16000 2 PREFILL-PROFILE 0 9 X=1
done
date -u +%FT%TZ
