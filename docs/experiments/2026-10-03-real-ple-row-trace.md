# Real Strata PLE row trace and bounded CUDA cache, 2026-10-03

## Purpose and safeguards

The [bounded cache smoke](2026-10-03-bounded-ple-cache-smoke.md) initially
used constructed row sequences. This run captured the actual 16 PLE row IDs
computed by an isolated Linux Strata engine while it processed a model
request. The engine change is guarded by the new
`STRATA_NEXT_EXPERIMENTAL_PLE_TRACE=ON` CMake option, whose default is OFF.
Even in that build, a new private `STRATA_PLE_ROW_TRACE_PATH` must be set.
The trace file was created exclusively with mode `0600`; it contained row
IDs, not prompt text or model weights. No installed service, test endpoint,
or original Strata checkout was changed.

The host was the Linux RTX 5090, NVIDIA driver 595.91.07, CUDA 13.2.86.
The model was Qwen3.8-Flash-Next IQ3_S with the two pinned GGUF shard
SHA-256 values `4c1eb2ceb4915e1192f4f386021897bde56a97f40a0bb78bb86465e0f7d2aca3`
and `316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113`.
The native pack and normal K+V, expert, prefill, and speculation settings
came from the private baseline server configuration. The experimental
engine was built from repository base commit `139efbd` plus the trace patch.
The trace-enabled binary SHA-256 was
`91b0c6dc91a2c666b102cc8a55840df06391f8937b2369374b921fdcc9bed3e2`.
The same isolated source was then rebuilt with the trace option OFF. Its
binary SHA-256 was
`1f2f9325539a2a7ee4bc2a547ad0a92582c70d30ab56add56c53092377955a0a`.
That binary contained no trace environment marker and created no trace file.

The short text-only prompt repeated the same public programming sentence
128 times. The pinned tokenizer produced 2,432 tokens; greedy generation was
limited to 16 new tokens. The process completed with exit code 0. This input
checks capture and decoding on the real model, but its repetition makes it
unsuitable for an agent cache hit-rate or speed estimate. Its first-request
wall time included model loading and trace I/O. The engine reported 2,431
prefill tokens; the trace held 2,450 data lines (plus one header), including
the prompt and subsequent decode/speculative row calculations. Trace SHA-256
was `630a7c2dc444afd67174d9979d7f827d40e112ee0f413ea5ae3fd5f908f92c3f`.

An independent offline hash of the same 2,432 prompt token IDs matched
**all 38,912 row IDs** in the trace's first 2,432 lines, with no shift.
This confirms that the captured indices and line order reflect the pinned
Strata PLE hash for this request. The remaining 18 lines were generated or
speculative work and were not paired with a separate token-ID oracle.
The untraced control processed the same 2,432 prompt IDs and returned the
**same 16 greedy output IDs**. Their little-endian u32 sequence SHA-256 was
`1ec6b37e9ef3cc07a5c84c58437def212a508fd5f5e9c948bd8159be5ad30bc2`.
This is a non-lossy output check for this one short request, not a broader
quality gate or paired throughput measurement.

## Real trace through the isolated GPU cache

The full trace contained 39,200 row accesses but only 328 unique IDs. The
ideal 1 MiB row cache screen reported 99.1633% hits; 16- and 64-row blocks
had the same ideal hit rate on this repeated input but admitted 16x and 64x
more compressed payload for the compulsory misses. The 1 MiB screen assumed
50 bytes per slot and free metadata. The CUDA prototype actually reserves
64 bytes per row slot, so its physical capacity is 16,384 rows. Both sizes
are much larger than the 328 unique IDs here.

`scripts/split-ple-row-trace.py` preserved per-token order and mapped the
global IDs into the archive's two PLE records. The first record had 10 rows
per token, the second six. The split trace SHA-256 values were
`f487da779c5eadbd8adcb028c51b0ee3aeca3c4aab72c99303abe6e70112034d`
and `f40043c0afb5d0d0c4f6b86297e795b910b1894d01a51a6d30bc1fffb1dfe536`.
On each record, `strata-kar-row-cache-smoke` verified the same private KAR
archive's payload CRCs and ran the exact captured row batches through the
compressed 1 MiB VRAM cache and CUDA decoder.

| KAR PLE part | Batches | Row accesses | Hits | Misses | Compressed bytes admitted | Actual H2D argument bytes | CPU/CUDA values |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 001 of 002 | 2,450 | 24,500 | 24,298 | 202 | 10,100 | 109,312 | Exact for every batch |
| 002 of 002 | 2,450 | 14,700 | 14,574 | 126 | 6,300 | 65,856 | Exact for every batch |

The H2D byte column counts update records and per-batch slot IDs; it excludes
the one-time eight-byte codebook upload and CUDA driver transaction overhead.

The KAR archive's source-side SHA-256 was
`536d612ca60eab460cb978f51748fc6fa4e9d611d4601e777884e8b51385afa5`;
as [previously recorded](2026-10-03-kar-ple-ab.md), the remote file was not
separately SHA-checked. The archive CRC pass took 115.6 s and 90.4 s in the
two separate invocations. The CUDA-event stage sums were 10.55 ms and
9.80 ms across 2,450 batches per part. They exclude archive verification,
CPU LRU planning, output readback, reference decoding, PLE projection, and
the rest of inference; pageable input memory may add host-side staging not
represented by those events. They are not paired A/B request timings.

The captured row sequence and both CUDA outputs establish a concrete
functional path from real model PLE indices to bounded compressed-VRAM
admission and exact CPU/CUDA reconstruction. The CUDA cache is still a
separate executable, not the serving PLE consumer. The prompt's heavy
repetition, absent expert/KV contention, and lack of a paired quality suite
prevent any inference speed or model-quality claim. Next, capture a varied
agent or code prompt, wire the cache into serving, then run paired end-to-end
speed and quality gates before considering a test-runtime switch.
