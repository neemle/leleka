#!/usr/bin/env bash
# HOLDER JOB. Plan 6c, tier-swap bursts: two more CONTROL placements for the control-relative gate. The first gate run (`…-placement-gate-teacher-forced-owner-default-vs-every2-swaps48-vs-every2-swaps96-vs-pcie-share-055-control`)
# had one control (share 0.55); the single-row max of an ordinary placement change is heavy-tailed (earlier controls on the old placement: 0.746 / 0.665, this one 0.398), so the rule "<= 1.25 x the control" needs the spread of
# several controls. Same binary, same environment and the same reference process (idP1.full of that run, copied; SKIP_P1): P2 = share 0.75, P3 = share 0.35 (vanilla's), both on quota=no.
unset ID_BIN P1_ENV P2_ENV P3_ENV P4_ENV ID_OUT MAX_NEW ADAPT SKIP_P1 D DR
( cd /data/leleka-e2e/prefill-latency/host-round && sha256sum --quiet -c MANIFEST.sha256 ) || { echo "host-round inputs do not match MANIFEST.sha256" >&2; exit 3; }
export D=/data/leleka-e2e/prefill-latency/host-round/dt DR=/data/leleka-e2e/draft-round
export ID_BIN=rt-host-round-ple-on-chain-71354841ede0 MAX_NEW=240 ADAPT=4 SKIP_P1=1
export ID_OUT=/data/leleka-e2e/prefill-latency/runs/decode-tier-swap-bursts-placement-gate-more-controls-owner-default-pcie-share-075-and-035
REF=/data/leleka-e2e/prefill-latency/runs/decode-tier-swap-bursts-placement-gate-teacher-forced-owner-default-vs-every2-swaps48-vs-every2-swaps96-vs-pcie-share-055-control/idP1.full
mkdir -p "$ID_OUT" && cp -n "$REF" "$ID_OUT/idP1.full"
export P2_ENV="LELEKA_ORIGINAL_SERVE_EXPERT_PER_LAYER=no LELEKA_ORIGINAL_SERVE_PCIE_FRAC=0.75"
export P3_ENV="LELEKA_ORIGINAL_SERVE_EXPERT_PER_LAYER=no LELEKA_ORIGINAL_SERVE_PCIE_FRAC=0.35"
ln -sfn /data/leleka-e2e/decode/dt/tools "$D/tools"   # q_pair.py, q_tail_gate.py (the gate reads $D/tools)
unset LELEKA_KAR_SPARSE_EXTENTS_SHA256
if [ -n "${LELEKA_STRA169_KAR_FD:-}" ] && [ -e "/proc/self/fd/$LELEKA_STRA169_KAR_FD" ]; then
  read -r kar_size kar_blocks < <(stat -L -c "%s %b" "/proc/self/fd/$LELEKA_STRA169_KAR_FD")
  if [ $(( kar_blocks * 512 * 2 )) -lt "$kar_size" ]; then export LELEKA_KAR_SPARSE_EXTENTS_SHA256=7568b1211419a7c10a9b39a86230f75b7fa9c02839e36c9b5f2494ec7af72143; fi
fi
exec bash /data/leleka-e2e/spd-gap/tools/draftround-id.sh
