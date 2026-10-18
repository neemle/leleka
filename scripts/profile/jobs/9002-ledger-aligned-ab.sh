# claude/ledger: page-aligned expert copies (LELEKA_PREFILL_ALIGNED_COPY, default on in rt-aligned) against the literal unaligned pieces, same binary.
# 1) bit gate: FNV-1a hash of the final residual R of every chunk + greedy ids, both arms (must be identical);
# 2) CUPTI trace of the new arm (H2D GB/s of the ring copies); 3) timing ABAB, untraced, second pass of each process.
source ~/work/ledger/ledger-common.sh
mem_ok 30 || { echo "abort: MemAvailable < 30 GiB"; exit 3; }
export BIN=$LD/bin/rt-aligned
header
port_long hash-aligned-1 16000 1 PREFILL-PROFILE 0 9 LELEKA_TRACE_PREFILL_R=1 LELEKA_PREFILL_ALIGNED_COPY=1
port_long hash-aligned-0 16000 1 PREFILL-PROFILE 0 9 LELEKA_TRACE_PREFILL_R=1 LELEKA_PREFILL_ALIGNED_COPY=0
port_long port-16k-aligned 16000 2 PREFILL-PROFILE 2 9 LELEKA_PREFILL_ALIGNED_COPY=1
for arm in 0 1 0 1; do port_long ab-aligned-$arm 16000 2 PREFILL-PROFILE 0 9 LELEKA_PREFILL_ALIGNED_COPY=$arm; done
date -u +%FT%TZ
