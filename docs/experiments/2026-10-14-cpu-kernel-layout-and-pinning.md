# CPU kernel experiments: activation layout and thread pinning (STRA-211, STRA-214 input)

**Status:** exploratory. Kernel-level numbers only. No inference was run, no claim about tokens per second, and the
machine was not in a controlled state, so nothing here is an accepted performance result (charter 4.3/4.4, Gate D).

## Setup

- Machine: reference laptop `RHW-WIN-265U-NPU r1` (Core Ultra 7 265U, one DDR5 module). The drift fields of that record
  were NOT re-captured for these runs, and the OS was running its normal desktop load (browsers, security agent), so the
  record's benchmark pre-conditions are not met.
- Software: Windows 11 build 26100, MSVC 19.50.35717 (`/O2 /arch:AVX2`), Rust 1.99.0, code of commit `164bfa6` plus the
  experimental functions in this change.
- Data: 767 MiB of pseudo-random MXFP4 weights (526,344 rows of 90 blocks, the gpt-oss-20b hidden size 2880) and one
  Q8_0 activation row. Weight bytes read per second are reported. Free RAM about 7.7 GB.
- Method: variants are interleaved inside every repeat in a rotating order and compared as **paired ratios** against the
  first variant, because the absolute speed of the same kernel changed by almost 2x between runs.

## Core topology (observed)

12 physical cores: 2 of the faster efficiency class (4 logical threads with SMT) and 10 of the slower class (8 E-cores and
2 low-power E-cores, no SMT). A run with 8 to 10 threads therefore uses mostly the slower cores.

## Results

Raw memory read bandwidth, measured twice with a plain C streaming program, was stable: about 36 GB/s at 10 or more
threads (36.3 first, 36.5 second).

| Run | Kernel | threads 1 / 4 / 8 / 10 (best GB/s) |
| --- | --- | --- |
| first (`bench_mxfp4`, 7 repeats, sequential) | AVX-VNNI ggml layout | 5.2 / 18.2 / 27.5 / 28.1 |
| first | AVX2 ggml layout | 5.5 / 16.5 / 25.8 / 27.7 |
| second (`bench_variants`, 15 interleaved repeats, medians) | AVX2 ggml layout | 5.8 / 12.2 / 12.4 / 13.7 |

The same AVX2 kernel measured 27.7 GB/s in the first run and 13.7 GB/s in the second at 10 threads, with raw memory
bandwidth unchanged. The cause is unknown (candidates: scheduler placement on the slower cores, power state, background
load). Absolute kernel numbers from these runs must not be quoted.

Paired ratios against the ggml-layout AVX2 kernel (median [min .. max] of 15 pairs):

| Variant | 1 thread | 4 threads | 8 threads | 10 threads |
| --- | --- | --- | --- | --- |
| q8r: f32 scales pre-converted, 2 accumulators | 1.255 [0.74 .. 1.39] | 1.135 [0.95 .. 1.26] | 1.088 [1.00 .. 1.49] | 1.035 [0.75 .. 2.99] |
| q8r4: same layout, 4 blocks and 4 accumulators per iteration | 1.316 [1.06 .. 1.41] | 1.130 [0.96 .. 1.28] | 1.127 [0.88 .. 1.38] | 1.061 [0.78 .. 2.88] |
| AVX-VNNI, ggml layout | 1.036 [0.79 .. 1.20] | 1.040 [0.95 .. 1.18] | 1.075 [0.82 .. 1.33] | 1.034 [0.83 .. 2.83] |

Thread pinning (kernel q8r4, 11 interleaved repeats, ratio against no pinning, medians): pinning the fast cores first,
one thread per fast core first, or the slow cores only gave 0.78 to 1.07 at 2 to 12 threads, with ranges as wide as
0.47 to 1.66. No pinning policy beat the OS default.

## What can and cannot be said

- Single thread: the pre-converted layout with four accumulators was faster in all 15 pairs (1.06 to 1.41, median 1.32).
  The per-thread kernel is compute-bound, so this is plausible, and it is the only effect that survives the noise.
- Many threads: medians of 1.03 to 1.13 with ranges that include slowdowns; **inconclusive**, and expected, since the
  workload is then limited by memory bandwidth.
- Pinning: **no benefit found**; recorded as a negative result for this machine state.
- A proper decision needs the controlled conditions of the reference record: quiet machine, power plan and mode recorded,
  soak, repeated pairs, and the drift capture.

Experimental code: `leleka_dot_mxfp4_q8r_avx2` and `leleka_dot_mxfp4_q8r4_avx2` (tested for bit identity with the ggml-layout
kernel, and for the stated tolerance), `crates/cpu-sys/src/topology.rs`, and the three `bench_*` examples.
