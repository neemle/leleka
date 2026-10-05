# Bounded compressed PLE row cache smoke, 2026-10-03

## Setup

This is the first **functional** GPU cache probe following the
[offline row-locality screen](2026-10-03-ple-cache-reuse.md). The program
`gpu/kar/src/kar_row_cache_smoke.cu` was compiled on Linux for `sm_120` with
CUDA 13.2.86 and the repository's pinned `libkar` object. The new CMake target
also configured and built successfully with CUDA 13.2.86 and Ninja on that
host. Hardware was an
RTX 5090 (32,607 MiB reported VRAM), NVIDIA driver 595.91.07, 600 W reported
power limit. The private Qwen3.8-Flash-Next IQ3_S KAR v4 archive and its
provenance are described in the [paired KAR report](2026-10-03-kar-ple-ab.md).
The selected record was `per_layer_token_embd.weight#strata-part-001-of-002`
at level 2. Payload CRCs were verified before any row access; no full-archive
SHA-256 pass was added. The two pinned GGUF source-shard SHA-256 values are
`4c1eb2ceb4915e1192f4f386021897bde56a97f40a0bb78bb86465e0f7d2aca3`
and `316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113`.
The archive's source-side SHA-256 was
`536d612ca60eab460cb978f51748fc6fa4e9d611d4601e777884e8b51385afa5`;
the remote file was not independently SHA-checked, as recorded in the paired
report. The repository base before this probe was `49b091c`.

The probe reserves only a bounded compressed-row cache, an update buffer,
slot IDs, a four-entry codebook, and the current F32 output. The CPU maps
row IDs to slots with LRU replacement. Each missed PLE row admits 50
compressed bytes from the verified archive into a 64-byte VRAM slot. It
uploads a 56-byte update record per miss and four-byte slot ID per access;
the update record includes its slot number and two padding bytes. A CUDA
scatter kernel writes the row to its assigned slot, then another kernel
decodes the selected rows in VRAM. Every batch is compared byte for byte with
a fresh, independently gathered CPU decode of the encoded archive rows.

## Correctness checks

Both private traces used 16 row IDs per batch and a 1 MiB cache with 16,384
slots. The five-batch trace requested rows 0–15, reversed them, repeated
them, requested 100–115, then revisited 0–15. The eviction trace filled the
cache with rows 0–16,399, repeated the last 16, then revisited the first 16.
The observed counts matched the expected LRU behavior exactly.

| Trace | Batches | Accesses | Hits | Misses | Row bytes admitted | Actual H2D argument bytes | CPU parity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Reuse | 5 | 80 | 48 | 32 | 1,600 | 2,112 | Exact for all batches |
| Eviction | 1,027 | 16,432 | 16 | 16,416 | 820,800 | 985,024 | Exact for all batches |

The eviction run's archive CRC verification took 80,131 ms. The first run
preceded the verification-time field and did not record that duration. The
sum of CUDA-event stages was 0.105 ms for five reuse batches and 7.047 ms
for 1,027 eviction batches. Those event sums include update and slot-ID
copies plus the scatter and decode kernels. The source arrays were ordinary
host memory, so the event sums may omit some host-side copy or staging time.
They exclude archive verification, CPU LRU lookup, output readback, CPU
reference decoding, and the rest of model inference. No throughput or
speedup claim follows. The output hash chains were `64284b0dfd5bfad9`
and `210c15ebb02c4a16`, respectively; exact per-batch CPU parity is the
stronger correctness check.

This smoke keeps 1 MiB of cache payload allocated; it does not hold a 10 GB
PLE record in VRAM. It proves compressed row admission, hits, eviction, and
CUDA decoding work together on the real archive under the tested traces.
It does **not** yet use actual model request row IDs or connect decoded rows
to Strata's PLE consumer. It does not establish model quality, expert/KV
pressure, or end-to-end agent speed. The next step is a captured prefill and
decode row trace, then serving-path integration with a quality gate and
paired throughput measurement against the native baseline.
