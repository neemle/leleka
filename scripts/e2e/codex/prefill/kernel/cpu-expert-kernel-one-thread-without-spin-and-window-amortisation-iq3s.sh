#!/usr/bin/env bash
# Stage 6b step 2b (CPU only, follows cpu-expert-kernel-resident-vs-streamed-and-pool-window-hot-vs-cold-iq3s): is the Rust expert kernel really about 2x slower than the Original's, or is it the harness?
#  - `kab time` (Original C++) times ONE thread, no pool; the Rust twin `kernel_ab time` goes through DirectCpuPool(1): a host AND a spinning worker on the ONE pinned CPU (STRATA_POOL_SPIN_US spin steals the CPU from the host). Repeat the twin with the spin off.
#  - The real pool with ONE worker pinned to ONE CPU (spin off): the clean single-thread cost of the Rust kernel in the pool path (HOT = same expert, cache-resident).
#  - Window amortisation: 15 workers, k = 1, 2, 4, 8, 16 experts per window (job 980 measured 37 us per CPU entry for the port against 35 us for the Original, parity-audit-5090.md row 9; the window sizes there were larger).
# Run only when no engine runs. Cases: 21-20 = IQ3_S gate/up + IQ4_NL down (the product), 18-20 = IQ3_XXS (the earlier alternation record).
set -u
T=/data/leleka-e2e/prefill-latency/tools
OUT=/data/leleka-e2e/prefill-latency/runs/cpu-expert-kernel-one-thread-without-spin-and-window-amortisation-iq3s
D=/data/leleka-e2e/runs/kernel-ab/final
KAB=/data/leleka-e2e/build/kernel-ab-317/kab
RB=$T/kernel_ab-pool-window
mkdir -p "$OUT"
( cd "$T" && sha256sum -c --ignore-missing SHA256SUMS ) >"$OUT/tools-check.txt" 2>&1 || { echo "tool digest mismatch" >&2; exit 1; }
sha256sum "$KAB" "$RB" >"$OUT/tools.sha256"
for c in 21-20-r1 18-20-r1; do
  "$KAB" time --run-dir "$D" --case "$c" --slices 50 --pin 9 --out "$OUT/kab-cpp-$c.json" >"$OUT/kab-cpp-$c.log" 2>&1
  STRATA_POOL_SPIN_US=0 "$RB" time --run-dir "$D" --case "$c" --slices 50 --pin 9 --out "$OUT/kab-rust-nospin-$c.json" >"$OUT/kab-rust-nospin-$c.log" 2>&1
  "$RB" time --run-dir "$D" --case "$c" --slices 50 --pin 9 --out "$OUT/kab-rust-spin-$c.json" >"$OUT/kab-rust-spin-$c.log" 2>&1
done
export LELEKA_POOL_TIMING=layers
STRATA_POOL_SPIN_US=0 taskset -c 9 "$RB" pool-window --run-dir "$D" --case 21-20-r1 --workers 1 --bank-experts 256 --ks 1,2 --windows 300 >"$OUT/pool-window-w1-pinned-nospin.txt" 2>&1
"$RB" pool-window --run-dir "$D" --case 21-20-r1 --workers 15 --ks 1,2,4,8,16 --windows 300 >"$OUT/pool-window-w15-k1-16.txt" 2>&1
echo done >"$OUT/DONE"
