# Expert-cache pressure from a proposed 10 GiB resident KAR record, 2026-10-03

## Question and method

On the 32 GB RTX 5090, can Strata give 10 GiB to one compressed PLE record
without a material cost to its expert cache? This is a **capacity-pressure
probe**, not a KAR-serving run. The model still read its ordinary IQ4_NL PLE
table and all other normal weights. Only Strata's `--vram-reserve-mib` changed:
700 MiB in the baseline arm and 10,940 MiB in the pressure arm. The extra
10,240 MiB matches the approximate 10 GiB footprint of the first resident
level-2 PLE record measured in [the CUDA row report](2026-10-03-gpu-resident-rows.md).
The reserve is a planner budget, not an actual KAR allocation.

Hardware was one Linux RTX 5090 (32,607 MiB reported by `nvidia-smi`), NVIDIA
driver 595.91.07. The same Qwen3.8-Flash-Next IQ3_S native pack, source GGUF
shards, Strata binary (SHA-256
`0f62ffb4dd30561bd4e56cd5e4da412a09f56b7ef6a19f5e23d0cea7e4381b1f`),
and configuration were used in both arms; see
[the earlier paired report](2026-10-03-kar-ple-ab.md) for model digests. The
configuration used one 256K context, INT8 K+V, 32,768 resident KV cells,
MTP speculation depth 4, `--expert-cache auto`, and a native expert profile.
A private 54-token coding prompt produced 160 tokens in each run. The prompt's
SHA-256 was
`02119df5dbcaa7ae797e45fd4591ad1028c5d7e5f8c3b97a802529a8d2ecb2a7`.
The first cold pair was discarded from rate comparison because model loading
took 286.79 s in the first arm and 18.51 s in the second. The three measured
pairs alternated arm order A→B, B→A, A→B. The offline controller and private
raw output are under `scripts/bench-expert-reserve.py` and
`/home/para/.cache/strata-next/expert-reserve-warm-20261003/` respectively.

## Observation

| Measure | 700 MiB reserve | 10,940 MiB reserve |
| --- | ---: | ---: |
| Expert slots | 12,569 | 7,312 |
| Expert cache | 23.87 GiB | 13.86 GiB |
| Distinct CPU experts per layer, three runs | 1.34, 1.34, 1.34 | 3.35, 3.78, 3.47 |
| Distinct PCIe experts per layer, three runs | 0.90, 0.90, 0.90 | 3.06, 3.52, 3.21 |
| Decode tokens/s, paired in run order | 58.46, 105.96, 166.30 | 18.85, 81.10, 55.91 |
| Prefill tokens/s, paired in run order | 224.28, 129.01, 264.85 | 191.01, 109.49, 192.79 |

The reserve displaced **5,257 expert slots** and about **10.01 GiB** of the
expert cache. All three pressure-arm decode rates were lower, with paired
pressure/baseline ratios 0.322, 0.765, and 0.336. These rates have large
run-to-run variation. The model repeatedly stalled on NTFS reads during
loading; the reported full process wall times ranged from 18 to 288 seconds.
The 54-token prompt is not the required 256K workload. This small sample
does not estimate a reliable end-to-end slowdown or quantify quality.

Greedy output IDs differed between the arms starting at output index 1 in
all three pairs. The baseline arm's output was stable across its three runs;
the pressure arm produced two different 160-token sequences. Changing the
expert cache can change GPU/CPU expert arithmetic and routing, so an exact
greedy match was not assumed. No judged task-quality or tool-call gate was
run. The output difference is an additional reason not to treat this as a
runtime-acceptance test.

## Decision for the next prototype

Reserving an entire 10 GiB PLE part on a 32 GB card causes substantial expert
cache displacement before any CUDA row decoding is connected to inference.
The next prototype should bound PLE residency to selected blocks or packets,
or first reduce the expert cache footprint. It must then measure actual
admission/eviction, PLE decode and compute, expert hit/miss changes, and
paired full-model and agent quality. Keep the native runtime as the reference
until those gates pass.
