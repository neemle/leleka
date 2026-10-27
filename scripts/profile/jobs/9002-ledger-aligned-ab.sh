# claude/ledger: two port-only changes against the previous head, same binary (rt-ledger1), switches:
#   LELEKA_PREFILL_ALIGNED_COPY=0 + LELEKA_PREFILL_GUARD_GRID=64  = previous head behaviour (arm A)
#   defaults                                                      = page-aligned ring copies + full-grid QSA guards (arm C)
#   LELEKA_PREFILL_GUARD_GRID=64 only                             = aligned copies alone (arm B)
# 1) bit gate: FNV-1a hash of the final residual R of every chunk + greedy ids, arms A and C (must be identical);
# 2) CUPTI trace of arm C (H2D GB/s of the ring copies); 3) timing, untraced, second pass of each process, A C A C B.
source ~/work/ledger/ledger-common.sh
mem_ok 30 || { echo "abort: MemAvailable < 30 GiB"; exit 3; }
export BIN=$LD/bin/rt-ledger1
A_ARM="LELEKA_PREFILL_ALIGNED_COPY=0 LELEKA_PREFILL_GUARD_GRID=64"
header
port_long hash-A 16000 1 PREFILL-PROFILE 0 9 LELEKA_TRACE_PREFILL_R=1 $A_ARM
port_long hash-C 16000 1 PREFILL-PROFILE 0 9 LELEKA_TRACE_PREFILL_R=1
port_long port-16k-C 16000 2 PREFILL-PROFILE 2 9 X=1
port_long ab-A-1 16000 2 PREFILL-PROFILE 0 9 $A_ARM
port_long ab-C-1 16000 2 PREFILL-PROFILE 0 9 X=1
port_long ab-A-2 16000 2 PREFILL-PROFILE 0 9 $A_ARM
port_long ab-C-2 16000 2 PREFILL-PROFILE 0 9 X=1
port_long ab-B-1 16000 2 PREFILL-PROFILE 0 9 LELEKA_PREFILL_GUARD_GRID=64
date -u +%FT%TZ
