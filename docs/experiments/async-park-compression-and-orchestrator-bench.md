# Plan 6g, owner ideas 2026-11-12: asynchronous compression of parked blocks, and an orchestrator-mode benchmark

Analysis only: code and docs read, one small synthetic experiment, no GPU, no queue stub, no engine change. Companion of `docs/experiments/multiplexing-feasibility.md`
(numbers from it are quoted, not re-derived) and of `docs/design/memory-single-copy-and-elastic-state.md` C.4-C.6 / T8-T9, which already analysed compression of parked state
in November; this page adds the code-level payload formats, a measured codec test on a synthetic block, the switch-path decomposition and the benchmark design.

Labels: **M** = measured, source named; **C** = read from code; **E** = estimate by arithmetic from M numbers (arithmetic shown); **S** = measured on SYNTHETIC data (not the model); **U** = unknown.

## 0. Result

| Question | Answer |
|---|---|
| (A) Lossless ratio of a parked block | **E: 1.06x pessimistic, 1.17x central, 1.29x optimistic** (S: 1.05x / 1.17x / 1.23x on the K/V codes alone). Not measured on the model: no real parked block exists anywhere (searched the server). |
| (A) Time saved on a session switch | **None.** The switch copy is a host memcpy into the pinned K/V image at 13-14 GB/s (C, M), not a PCIe copy; PCIe carries only the 12 % index rows (about 6 ms at 180k). Decompression at 2.4-2.9 GB/s per core (S) needs about 8 threads to match the one-thread memcpy it replaces. |
| (A) RAM gained | One parked session shrinks by 5 % / 14 % / 22 % (180k: 2.81 -> 2.67 / 2.42 / 2.19 GB). Whole sessions kept (raw -> pessimistic / central / optimistic): 243k at 8 GiB 2 -> 2/2/2, at 13 GiB 3 -> 3/4/4; 180k at 8 GiB 3 -> 3/3/3, at 13 GiB 4 -> 5/5/6 (section A.5). About **+0.4 to +0.8 session**, i.e. +1 session at best. |
| (A) Recommendation | **MEASURE-FIRST, then probably NO-GO as a stand-alone feature.** Cost of the measurement: a 40-line logging hook, 0 extra GPU time when piggy-backed on a 243k run (about 0.4 GPU-h alone). Build the codec only if the measured K/V ratio is at least 1.3x (the T8 gate of the design doc). Cheaper levers first: lazy parking (T6/T7, about -3.2 GiB per live session), the cache budget itself, a parallel import memcpy (saves about 0.1 s per switch). |
| (B) Can Codex be made to fan out | Yes: Codex CLI 0.163.0 advertises the `multi_agent_v1` tool namespace in every request (M, `docs/e2e-run.md` 7); public docs: sub-agents are spawned by the model on request in the prompt, each child makes its own model requests in parallel, `[agents] max_threads` (default 6). Whether the Qwen3.5 IQ3 model calls the spawn tool reliably is **U** and is the first thing to test (step P0/P1). Fallback: N parallel `codex exec` sessions started by the harness. |
| (B) Cost | **about 3-3.5 GPU-hours** for the Leleka-only matrix (pilot 0.7 h + 3 repetitions x 43 min), about 5 GPU-hours with the vanilla `--parallel 1` / `--parallel 2 --batch-mtp` arms (needs the owner's word). Merge with step 1 of `multiplexing-feasibility.md` (2-3 GPU-h): the combined bill is about 4 h, not 6. |
| (B) Expected aggregate effect through today's time-sliced queue | **E: 0.97-1.18x of the same work done one session after another, central 1.03-1.08x**; against ONE agent doing the whole task alone about 0.95-1.08x (the orchestrator's serial plan/wait/merge requests eat the overlap). Not "several times". The benchmark's value is the switch cost, the tier penalty and the real overlap, with numbers instead of E. |

## A. Asynchronous compression of parked blocks

### A.1 What is parked, and in which format (C unless marked)

Code path: `QwenSession` park -> `ResidentQsaLayer::export_span` (`crates/engine-qwen35-cuda/src/qwen_forward/qsa_index/prompt_device/resident_device/resident_qsa_span_export_and_seal.rs`)
fills one `ParkedLayerSpan { first_token, tokens, kv: Vec<u8>, index: Vec<u8> }` per QSA layer; a `ParkedBlock` (`session_original_prompt.rs`) is 12 spans; a `ParkedSession`
(node) holds the GDN and PLE priors, the index checkpoint tails and the draft-ring snapshot. The store (`engine-core::prefix_cache`) is model-free and keeps them as plain host heap bytes.

| Component | Format | Bytes | Share of a block | Source |
|---|---|---:|---:|---|
| K codes | **int8**, symmetric, `clamp(rint(x/scale), -127, 127)`, 2 KV heads x 256 dims, one scale per 64 values | 512 B per cell and layer | 43.2 % | `crates/experimental-ref/src/kv_q8.rs`, `crates/context/src/geometry.rs` |
| V codes | int8, same | 512 B | 43.2 % | same |
| K / V scales | **fp16**, 8 per cell and layer (2 heads x 4 groups) | 16 B + 16 B | 2.7 % | same |
| pooled index rows | **fp32**, 128 values per 4-cell row (sum of four fp16-rounded keys, RMS-normalised, gamma, RoPE) | 512 B per 4 cells = 128 B per cell and layer | 10.8 % | `qsa_prompt_indexer.cu::pooled_value`, `OriginalQsaResidentIndex::ROW_BYTES` |
| **block total** | host layout is run-major per 4-cell page (K codes 2048 B, V codes 2048 B, K scales 64 B, V scales 64 B = 4224 B), index rows separate | **1,184 B per cell and layer, 14,208 B per token (12 layers)** | 100 % | `PAGE`, `prefix-cache.md` |
| node: GDN recurrent state | **fp32**, 36 layers, constant 112.2 MiB (117,669,888 B) plus a history window (`host_bytes = (values + history) x 4`) | about 127 MB per node with PLE history (fp32, 360 KiB), 12 index tails of 2,564 B and the draft-ring snapshot | n/a (constant per node) | `gdn_state.rs`, `memory-single-copy...md` C.1 |

There is no bf16/fp8 anywhere in a parked block: the "bf16 weight/KV" literature ratios do not transfer. K/V are already 8-bit, so the exponent-splitting tricks (ZipNN, DFloat11) have
nothing to split except the fp16 scales and the fp32 index rows, which are 14 % of the bytes. Other K/V formats exist (`Q4_0` 576 B, `K8V4` 816 B, keyless 528 B per cell); parking them
would be a lossy re-quantisation of an INT8 image and is out of scope (needs its own quality gate; not default).

### A.2 Lossless ratio

**No real parked block exists to measure.** Searched `/data/leleka-e2e` (read-only, files above 50 MB and `*.bin`/`*.raw`/`*.img`, names with kv/park/dump/ckpt): only model assets, build output and profiler
`sync.bin`. `LELEKA_ORIGINAL_SERVE_DUMP_ROUTING` dumps expert routing only. The T8 hook of the design doc was never built.

What is known without the model:

* **S, order-0 entropy and `zstd` on synthetic blocks** (script `scripts/memory/kv_block_compress_sim.py`, one 2048-token block of one layer in the real layout; three activation models; `zstd` 1.5.7 on the 9950X3D,
  one thread, `nice 19`, the box was loaded by a running GPU job (load 15), 2 MiB inputs, 2-3 iterations each, so the speeds are indicative, not benchmarks):

  | synthetic K/V model | entropy of codes | ideal x | zstd -1 / -3 x | zstd -19 x | zstd -1 compress, decompress (MB/s) |
  |---|---:|---:|---:|---:|---:|
  | Gaussian, no outliers (worst case) | 7.62 bit/B | 1.05 | 1.047 / 1.046 | n/a | 858 / 2413 |
  | per-channel outliers (log-normal scale sigma 0.7) | 6.79 | 1.18 | 1.171 / 1.171 | 1.170 (11-14 MB/s) | 880 / 2638 |
  | outliers + Student-t(4) tails | 6.49 | 1.23 | 1.226 / 1.226 | n/a | 884 / 2894 |
  | fp16 scales plane (K and V) | 5.85-6.58 | 1.22-1.37 | 1.24-1.36 | | 880-950 / 2330-2750 |
  | fp32 pooled index rows, raw | 6.67 (byte-plane mean) | 1.20 | **1.079** | | 929 / 2340 |
  | fp32 pooled index rows, byte-shuffled | | | **1.135-1.144** | | 1300 / 3880 |

  Reading: zstd at level 1 already reaches the order-0 entropy of the codes (levels 3 and 19 add nothing; -19 is 70x slower); LZ matching finds nothing in quantised activations, so `lz4` (not installed
  on the server) would sit at about 1.0x; the entropy stage is the whole gain. The index rows need the byte shuffle. The earlier `scripts/memory/entropy_bound.py` gave 1.06 / 1.14 / 1.20 for Gaussian / Laplace / Student-t vectors of width 128 and 1.20 (shuffled 1.16) for fp32 states; the two syntheses agree.
* **Real activations are probably better than Gaussian** (U): keys have outlier channels, which make the per-64 absmax large and leave the other channels on few levels; this is what the second and third rows model. Whether the
  real distribution is closer to row 1 or row 3 decides 1.05 against 1.23; the model itself must tell.
* **Literature, other dtypes**: Bf16 caches carry about 11 bits of entropy per scalar (about 30 % smaller, speculative-KV-coding blog), FP8 weights compress to about 83 % (Heilper and Singer, lossless compression of low-precision tensors),
  and the slack "collapses as the bit width falls" (same blog); that is consistent with 1.05-1.25 for int8 codes. Entropy-coded KV in KVComp is lossy end to end (quantisation first).

Estimate for a whole block and node (E; weights 1024 / 32 / 128 of 1184 B; codes, scales, index ratios per column; node = 112 MiB fp32 GDN state at 1.0 / 1.12 / 1.2 from `entropy_bound.py`):

| scenario | codes | scales | index | block ratio | node ratio |
|---|---:|---:|---:|---:|---:|
| pessimistic | 1.05 | 1.20 | 1.08 | **1.057** | 1.0 |
| central | 1.17 | 1.25 | 1.14 | **1.169** | 1.12 |
| optimistic | 1.30 | 1.35 | 1.20 | **1.290** | 1.2 |

### A.3 Where the time goes on a switch, and what compression does to it

Decomposition of the restore (C for the path, M for the totals from `prefix-cache.md` sections 2-3):

* K/V pages: `OriginalQsaMappedJournal::import_pages` -> `write_import_spans` -> `m.write(...)` into the **pinned mapped host image** (the authority for every cell; the 20-32k-cell VRAM window is
  refilled on demand after the resolver reset). This is a **host-to-host memcpy**, one thread, plus `context.synchronize()` before it. 180k tokens x 12 layers x 1056 B = 2.28 GB; measured 175-194 ms for 2.4-2.6 GB = **13-14 GB/s** (M).
* Pooled index rows: `OriginalQsaResidentIndex::import` writes into the **device** image: 180k x 12 x 128 B = 0.28 GB over PCIe at 45 GB/s = **about 6 ms** (E).
* So the owner's picture ("dominated by the PCIe copy; 2.6 GB = 60 ms at 45 GB/s") is not what runs: 60 ms is what the same bytes would cost over PCIe, the restore takes 3x that because it is
  a single-thread host memcpy. **The cheapest switch speed-up is a parallel memcpy**: 4 threads over the 12 layers x blocks would approach the DRAM limit (read 2.3 GB + write 2.3 GB at 74.5 GB/s
  shared = about 62 ms floor, E), saving about 100-130 ms per full switch at 180k, bitwise identical by construction. Not measured; it is a candidate row, not a result.

Effect of compression on that path (E, decompress 2.4 GB/s per thread from the S measurement, writing straight into the pinned image instead of memcpy):

| threads on the switch | decompress 180k (2.28 GB raw) | 243k | note |
|---|---:|---:|---|
| 1 | 950 ms | 1.2 s | 5x slower than today's 190 ms |
| 4 | 240 ms | 320 ms | about today's |
| 8 | 120 ms | 160 ms | about 0.6x of today; the same as a parallel memcpy would give without compression |
| GPU (nvCOMP-class) | does not apply | | see below |

So compression never makes the switch faster than an uncompressed parallel import; at best it hides inside it, and it takes up to 8 hardware threads at the one moment the engine thread is waiting. The switch is 0.07-0.3 s of an 8 s request (1-4 %); there
is no meaningful time to win there. **Where time can be won is eviction:** a session evicted for lack of RAM costs a cold prefill (28-31 s at 100k, 51-55 s at 180k, M) instead of 0.2 s, so the value of
extra capacity is about 250x the cost of the copy, but it only exists when the working set falls into the band between the raw and the compressed capacity (about 14 % of the budget wide).

**GPU-side decode (nvCOMP-style) is the wrong shape here.** The project links only the CUDA Driver API and loads sealed PTX built offline (no cuBLAS/nvCOMP dependency; `AGENTS.md`, `crates/cuda-driver`). A hand-written
GPU entropy decoder (Huffman/tANS LUT kernel, about 500-800 lines CUDA plus a seal cycle for sm_120 and sm_86) is possible, but the destination of 89 % of the bytes is the **host** K/V image: GPU decode would mean
compressed bytes up (2.0 GB), decode, raw bytes down (2.3 GB), both over the PCIe the prefill expert ring is using (44.6 GB/s measured over the copies, ledger U6). That is about 100 ms of PCIe plus the decode, no better than the 190 ms memcpy it replaces, and it
competes with the prefill that follows. Only the index rows (device-resident, 11 %) would benefit. No-go.

### A.4 Async compression: CPU budget (C/E)

* Hardware (M): the server is a Ryzen 9 9950X3D, 16 cores / 32 threads, 128 MiB L3; the engine takes **15 expert workers** (`docs/deploy.md`; `min(cores - 2, 15)`), one engine thread and the draft/stager threads. The design doc's note
  (C.5) says the 15 workers sit on 15 physical cores and the CPU leg is about 3.9 ms of a 15-18 ms round, so the spare capacity is **one physical core plus the SMT siblings (about 14-16 logical threads that share execution units with busy workers)** (U for the pinning layout). Decode is bound by host DRAM (CPU leg + PCIe reach 74.5 GB/s together, `roofline.md`), so a compressor competes for the scarce resource even when cores are free.
* The load is small if blocks are compressed **once, when they become cold**, not as a stream of whole sessions: a block is immutable; a request adds about one block (1.6-2.7k tokens = 23-39 MB raw, `prefix-cache.md`). At 0.85 GB/s per thread that is **about 30-45 ms of ONE thread per 8 s request (0.4-0.6 % of a thread)** and 1.2 GB/s of DRAM traffic for 30 ms. A cold 180k build (55 s of prefill) adds
  3.0 s of one thread (2.8 GB at 0.85 GB/s). Both are negligible next to 15 busy workers, but "negligible" for decode is exactly what the paired A/B must show (deploy.md measured: removing 7 of the 15 workers costs -2.4 %; a pure DRAM-bound neighbour at 1-2 % of 74.5 GB/s is expected to cost under 1 %, U).
* "Idle only" (the design doc's rule) is hard to meet for an agent: the gap between requests is 56-448 ms (M) and with several sessions there is no idle at all, so the compressor must run at idle priority beside the decode, with a cap of 1-2 threads.
* Policy that makes the whole thing small: compress only blocks of sessions that are **not the live one** (the live session's buffer holds its prefix; the same session continuing never reads its blocks, which is why lazy parking T6 saves 100 % of them for a single agent), and decompress on switch only the blocks the other session overwrote.

### A.5 RAM capacity (E)

Per session = blocks (14,208 B x tokens) + 2 nodes of 127 MB (a thinned session keeps its frontier and one previous node). Budgets: 8 GiB and 13 GiB are the measured `auto` values on the 5090 server with the 53.5 GiB engine footprint (`deploy.md`, `prefix-cache.md`); 27 GiB is what a 41 GB `MemAvailable` (observed on the server 2026-11-12 with a job running) would give at 75 %.

Parked size of one session, raw -> pessimistic / central / optimistic:

| tokens | raw | pessimistic | central | optimistic |
|---|---:|---:|---:|---:|
| 30k | 0.68 GB | 0.66 | 0.59 | 0.54 |
| 70k | 1.25 | 1.20 | 1.08 | 0.98 |
| 100k | 1.67 | 1.60 | 1.44 | 1.31 |
| 180k | 2.81 | 2.67 | 2.42 | 2.19 |
| 243k | 3.71 | 3.52 | 3.18 | 2.89 |

Sessions that fit (fractional; the integer part is what is kept):

| budget | tokens | raw | pessimistic | central | optimistic |
|---|---|---:|---:|---:|---:|
| 8 GiB | 70k | 6.88 | 7.19 | 7.97 | 8.74 |
| 8 GiB | 180k | 3.06 | 3.21 | 3.56 | 3.91 |
| 8 GiB | 243k | 2.32 | 2.44 | 2.70 | 2.97 |
| 13 GiB | 70k | 11.18 | 11.68 | 12.95 | 14.20 |
| 13 GiB | 180k | 4.96 | 5.22 | 5.78 | 6.36 |
| 13 GiB | 243k | 3.77 | 3.96 | 4.39 | 4.83 |
| 27 GiB | 70k | 23.2 | 24.3 | 26.9 | 29.5 |
| 27 GiB | 180k | 10.3 | 10.8 | 12.0 | 13.2 |
| 27 GiB | 243k | 7.8 | 8.2 | 9.1 | 10.0 |

In whole sessions the central scenario gains: 8 GiB 70k 6 -> 7, 180k 3 -> 3, 243k 2 -> 2; 13 GiB 70k 11 -> 12, 180k 4 -> 5, 243k 3 -> 4; 27 GiB 180k 10 -> 11-12, 243k 7 -> 9. **At the budgets that matter for 243k sessions
the gain is zero or one session**, and in the pessimistic case it is zero everywhere but 70k.

Comparison with the other levers (E): lazy parking removes the live session's blocks (3.2 GiB at 245k) = one full session at 8-13 GiB, more than the central compression gain, and costs 0.27 s on a switch (the same memcpy); raising the budget from
8 to 27 GiB (the single-copy work freed about 42 GB) = 3.4x capacity, 20x the central compression gain. Compression multiplies what is left after those, ~1.17x.

### A.6 Exactness

Lossless coding is exact if the round trip is checked: store `{codec, raw_len, crc}` per span, decompress straight into the destination, verify the crc, and on any mismatch drop the node (a miss, never wrong state). The existing
byte-for-byte parked tests (`parked_tests`: write back, export, compare) and the `prefix_bypass` equality check (restored vs full read) keep their meaning; the lossless class needs no quality gate beyond them. **Any lossy variant** (re-quantising to Q4/K8V4, fp16 GDN
state) changes numerics and stays an experimental mode behind its own gate (`AGENTS.md`); not proposed here.

### A.7 Recommendation: measure-first, expected NO-GO as a stand-alone feature

1. **The minimal hook (T8), cost about 40 lines, no behaviour change**: in `ResidentQsaLayer::export_span` (K/V and index vectors are in hand) and where the node's GDN image is cloned (`session_park_and_qsa_owners.rs`), behind
   `LELEKA_PREFIX_DUMP_STATS=1`, log per block and layer the 256-bin histogram entropy of the K codes, V codes, K scales, V scales, index byte-planes, and for nodes of the GDN byte-planes; optionally `LELEKA_PREFIX_DUMP_DIR=/data/leleka-e2e/prefill-latency/<task>/` writing 3 blocks (early, middle, late of one 243k replay; at the 2048 grid a block is 29 MB over the 12 layers, 87 MB in all; at the 8192 grid 116 MB each) and one node (127 MB) for `zstd -1/-3`, the byte shuffle and the speed test on the real bytes (about 215 MB at the 2048 grid). Entropy lines cost nothing and prove the ideal ratio (zstd reached the order-0 bound on every synthetic plane). It rides on any job that already replays a 243k session
   (the `q245`/`fixbug-ledger` replays); alone, one 243k replay is about 0.4 GPU-h. `/data` has about 2 GB free, so dump only the sub-samples and move them to `garbage/` afterwards.
2. **Gate (from the design doc):** build the codec only if the measured K/V ratio is at least **1.3x** or the GDN ratio at least 1.3x. On the S data only the optimistic column reaches it.
3. If it passes: compress once per cold block with `zstd` level 1 (a Rust port or a vendored decoder, since the production binary may not link a library: a Huffman/FSE encoder is about 600 lines; this is a new dependency decision for the owner), 1-2 idle-priority threads, decompress on 4-8 threads straight into the pinned image on a switch; acceptance = bytes equal (property tests + `prefix_bypass`), paired A/B of decode tok/s with the compressor running against not running (A/A floor +-1-2 %), RAM series.
4. **Do first, in this order** (all cheaper and larger): T6/T7 lazy parking, a decision on the budget cap (T2/T11), a parallel import memcpy (candidate, E -100..-130 ms per switch at 180k), then T8.

## B. Orchestrator-mode benchmark (design, not run)

### B.1 Why this benchmark

The earlier analysis found no overlapping requests in 4 recorded sessions (227 requests, 0 negative gaps) and no `multi_agent_v1` call in 750 recorded rounds. With a Codex that orchestrates sub-agents, concurrent requests to the gateway are guaranteed, so what Leleka does with them
(FIFO queue, one generation at a time, cache switch per request) becomes the product behaviour, not an edge case.

### B.2 What Leleka and vanilla Strata do with concurrent requests today

| | Leleka (this repo) | vanilla Strata `--parallel 1` (our compare arms) | vanilla `--parallel N` / `--batch-mtp` |
|---|---|---|---|
| Admission | gateway `max_in_flight_requests` 17 (429 beyond); `mpsc(16)`; one worker task | the server queue: "one request at a time, the others wait" (`BATCHING.md` line 3) | up to N slots decode together |
| Execution | strictly serial, FIFO, no preemption of a prefill (cancel takes up to one chunk, 1.6 s at 2048) | serial; conversation cache parks the other session's history (on by default with an auto budget) | every verify window carries one token of each slot; per-slot GDN/QSA/PLE state; a slot costs 0.56 GiB VRAM at 32K |
| Switch | prefix store restore: 1-3 ms no-copy, 0.07-0.3 s when blocks were overwritten (M/E, 101 ms at 98k, 175-194 ms at 172-180k) + 98-109 ms decode-graph re-record per request (with or without a switch) | 50-60 ms per short conversation restore (DETAILS/BATCHING); a long prompt gives way to a short one (`BYIELD`) | n/a |
| Their own gain from batching | none | none | 4 concurrent requests on a 12 GB card: 63.1 vs 70.7 tok/s one after another (-11 %); PRO 6000 Blackwell all-in-VRAM: 179 -> 268-312 tok/s at 4 (+50..74 %); 2x3080: +15 %; PRO 5000: +31..39 % at 2-4 clients (vendor numbers, BATCHING.md). Setup advice: only where the expert cache holds at least half the experts; our 5090 tier holds 49.6 % |

### B.3 How to make Codex produce concurrent requests

Facts: the harness uses `codex exec --json --skip-git-repo-check -C <ws> "<prompt>"` with Codex CLI **0.163.0** (`run-codex.sh`; config rendered from `scripts/e2e/codex/config.toml.tmpl`: `approval_policy = "never"`, `sandbox_mode = "workspace-write"`, `wire_api = "responses"`, `stream_idle_timeout_ms = 900000`, `request_max_retries = 2`). Every request of this version already carries the `multi_agent_v1` namespace (10 KB) and `parallel_tool_calls: true` (M, `docs/e2e-run.md` 7), so the sub-agent tools exist and are on in the shipped version. Public documentation (OpenAI Codex docs, "Subagents") says:

* sub-agents are spawned **by the model when the prompt asks for it** ("spawn two agents", "one agent per point", say how to split, whether to wait, what to return); built-in agents `default`, `worker`, `explorer`; children inherit the parent's model and reasoning effort;
* config under `[agents]`: `max_threads` (legacy alias, third-party docs: default 6) / `max_concurrent_threads_per_session`, `max_depth` (default 1: the root spawns children, no grandchildren), `job_max_runtime_seconds` (CSV jobs); a flag `multi_agent` can be set by `--enable multi_agent` or `[features] multi_agent = true` in builds where it is not yet default;
* "each child performs its own model inference and tool invocations" in parallel threads: that is the source of concurrent `POST /v1/responses`.
* Not in the public text, **U** until tried: that `codex exec` (non-interactive) runs the spawn tools to completion under `approval_policy = "never"`; that the Qwen3.5 IQ3 model calls them correctly (a 10 KB tool namespace is one more place for tool-call integrity to fail); the headers/instructions of a child's requests (whether its first 8192 tokens equal the parent's, which decides prefix-cache sharing).

**Step P0, CPU only, about 1 hour:** run the real Codex binary (already installed on the server for the harness) against `scripts/e2e/codex/mock_responses.py` extended to script a `spawn_agent`-style call, record the `multi_agent_v1` schema (tool names, parameters), the number and timing of concurrent requests children issue, the per-request headers (`session_id`/thread id) and the common prefix length of parent and child requests. This answers the "can the CLI fan out" question without a GPU.

**If the model will not spawn (Fallback H): N parallel Codex sessions from the harness.** `cell.py` already takes a free proxy port, a cell directory and `--active-dir` per cell (concurrency-safe, `multiplexing-feasibility.md` section 4): start the N cells of one boot together, each with its own sub-task prompt; the stack is shared. This does not test Codex's orchestrator, but it produces the same request pattern with controlled work.

### B.4 Task and arms

Task: **`nestng-crm`** (`scripts/e2e/codex/tasks/nestng-crm`, 56-check `accept.py`, 30-70 rounds, two disjoint trees `backend/` (NestJS) and `frontend/` (Angular 20)) is naturally parallel: backend API + its jest/e2e tests, frontend pages + build, then a short README and a verification pass. A multi-part refactor
(`refactor-shop`) is a second choice (parts are independent files but the shared seed makes conflicts likely). `ttt` is too small (14-21 rounds) for N>2 but works as a cheap stress (4 x ttt).
The split prompt is the task's own text cut at the Backend / Frontend boundary (same acceptance); the orchestrator prompt adds only: "Spawn one worker for `backend/` and one for `frontend/`, wait for both, then write README.md and run both builds and test commands yourself; do not spawn further agents."

| Arm | What runs | Purpose |
|---|---|---|
| S1 | one session, the full prompt (the existing cell) | reference single-agent wall (LEL CRM M: 488 s, 54 rounds, 163 tok/s) |
| S2 | backend session, then frontend session, fresh contexts, strictly sequential (harness) | the correct sequential baseline for the same sub-tasks |
| H2 | the same two sub-task sessions started together (harness fan-out) | time-sliced queue with controlled work |
| O | one orchestrator prompt, Codex spawns 2 (and in a second variant 3-4) sub-agents | the real orchestrator mode (if P0 passes) |
| H4 (optional) | 4 x `ttt` started together | queue depth 4, switch and tier penalty |
| V1 / V2 / V4 (optional, owner's word) | vanilla `--parallel 1`, `--parallel 2 --batch-mtp`, `--parallel 4 --batch-mtp`, arms S2/H2/O | what batching gives on this card; the reference of any "several times" claim |

Quality: temperature 0 as in the existing cells; accepted by the same `accept.py` (strict) and the relaxed `reaccept-1` version, both reported (rule from the ledger, 2026-11-12); the workspace of parallel children must be disjoint, merge conflicts counted as failures. Paired reps: 3 blocks, arm order rotated, same boot per block (no cross-boot comparisons), release pinned by the PROVENANCE commit.

### B.5 Metrics (from `requests.log`: admitted, engine_start, first_token, session id; `proxy/rounds.jsonl`; `mon.csv`)

* **Wall to accepted result** per arm (primary, but CRM wall sd is 21-112 s on 430-540 s: effects below about 15-20 % cannot be resolved with n=3; this is why the other metrics matter).
* **Aggregate tok/s** = sum of committed output tokens / wall, and **engine duty cycle** = sum of engine-busy intervals / wall; **overlap recovered** = seconds in which the engine served request k while another session was in tool/think time.
* **Per-session tok/s** (decode tokens / decode time of its requests, expected unchanged) and **per-session pace** (tokens / wall, expected about 1/N).
* **TTFT** and **queue wait** (`engine_start - admitted`) per request, p50/p90, expected (N-1) x 8 s; **switch cost** per request (`prefix_import_ms`, `reused_tokens`, `prefix_hit`, graph re-record) and the **tier penalty** (VRAM expert share, hit share by request ordinal after a switch vs same session continuing).
* Rounds and requests per session (trajectory length differs between greedy runs), sub-agents actually spawned and their request counts, 429 or timeout events, tool-call failures.
* **VRAM min free** (rule: at least 315 MiB, M 338-340 MiB on the 243k runs), **RAM** `MemAvailable` min, prefix-store used/budget/evicted/rejected (extra sessions raise eviction).
* Acceptance: pass/total of both accept versions.

### B.6 Expected effect: when the time-sliced queue helps and when not (E from M)

Model for N sessions of equal work, per-request model time m, tool/think gap g (gamma = g/m = (wall - model)/model over a cell), switch overhead sigma per request (switch + unmeasured tier penalty, relative to m). Sequential = N m (1 + gamma). Queue (N large enough to keep the engine full, N >= 1 + gamma) = N m (1 + sigma) + a serial head and tail. So

  speed-up = (1 + gamma) / (1 + sigma), capped by the serial parts of the orchestrator.

* M gamma from `docs/e2e-data/codex-compare/compare.csv` (3 reps each): LEL CRM **0.089** (0.067-0.117), LEL ttt 0.034, VAN CRM 0.194 (0.074-0.387), VANL CRM 0.224, VAN ttt 0.037. M trace gaps (4 recorded sessions): 1.0-2.0 % of wall (`docs/e2e-data/*-trace.csv`).
* M sigma pieces: switch 0.07-0.3 s on an 8.3-8.4 s request (CRM LEL 395.7 s / 47 rounds) = 0.8-3.6 %; tier penalty U (cold-tier hit gap 3.1 points = about 1.5 % of decode, E from 0.0021 point/slot and 0.67 %/192 slots); say sigma 1-6 %.

| gamma | sigma 1 % | sigma 3.6 % | sigma 6 % |
|---|---:|---:|---:|
| 0.034 (LEL ttt) | 1.024 | 0.998 | 0.976 |
| 0.089 (LEL CRM) | 1.078 | 1.051 | 1.027 |
| 0.194 (vanilla-like waits) | 1.18 | 1.15 | 1.13 |

* **Trace-driven check** (`scripts/memory/queue_gap_sim.py`, S/M: recorded service times and gaps of the four sessions, FIFO engine, pairs and all four together): concurrent makespan against the sum of solo walls = **0.993-1.010 with a 0.1-0.3 s switch at the recorded speeds; 0.98-1.025 if decode were 2.5x faster with the same gaps**. The recorded sessions have so little idle (1-2 %) that the queue cannot gain more than 1-2 %, and a 0.3 s switch erases it.
* **Orchestrator end to end (E):** CRM model time 448 s (LEL mean). Split into two children, the queue makespan is about 448 x (1 + 0.01..0.04) + serial plan/wait/merge requests (about 20 s, which do not overlap) = 472-486 s, against S1 488 s and S2 (sequential children plus the same serial parts) about 505-515 s: **O/S2 about 1.03-1.08, O/S1 about 1.00-1.03**, with the trajectory noise (wall sd 21-112 s) much larger than the effect. With vanilla-like waits (gamma 0.19) up to 1.1-1.15.
* **When the queue helps:** (1) long tool waits while other agents have work: builds, test suites (`ng build` 20-60 s, jest runs) in a child while another child decodes: this is the gamma term; (2) any cache-less alternative: against a single-slot engine that re-prefills on a switch the cache saves 3.5-5.5x at 70k (E, `multiplexing-feasibility.md` 2.4; M sum of TTFT 1,200 s -> 244 s on the 4-session trace); (3) fairness: a child's short request is not blocked behind the orchestrator for more than one request.
* **When it does not:** (1) tool time is small (gamma below sigma, ttt-like tasks): the queue is a wash or slightly negative; (2) the engine is the bottleneck with N >= 2: per-session pace is 1/N and the wall to the last result is the sum of model times, no matter how many agents; (3) a cold 180k prefill (55 s) blocks all (FIFO, no preemption); (4) more sessions than the RAM budget keeps (A.5) turn switches into cold prefills; (5) each child's first request is a cold prefill of its own context (1-9 s; 9.3k tokens of shared system+tools are cached only if the first 8192-token block is identical to the parent's, U).
* Simultaneous decode (not built) is a separate, later step: E 1.0-1.3x at N=2 on top (`multiplexing-feasibility.md` 3.2); vanilla already has it opt-in.

### B.7 GPU cost

| Step | Content | GPU |
|---|---|---:|
| P0 | mock-server run of the real Codex: tool schema, concurrency pattern, prefix overlap | 0 (CPU, about 1 h) |
| P1 pilot | one boot (about 6 min) + O prompt x1 + H2 x1: do children spawn, do 2 requests overlap, no 429/timeouts | 0.7 h |
| Main | per block: boot 6 + S1 8 + S2 9 + H2 9 + O 10 = 42 min, x3 blocks, order rotated | 2.1 h |
| H4 stress (optional) | 4 x ttt together, about 10 min per block | +0.5 h |
| Vanilla V1/V2/V4 (optional, owner's word) | boot 6 + S2 9 + H2 9 + O 10 = 34 min x3 | +1.7 h |
| Total | | **about 3-3.5 h Leleka-only; about 5 h with vanilla** |

Shares the stack start and guards with `cmp_codex_job.sh`; a new stub only needs the concurrent launcher (the harness runs cells sequentially in `run_cells`). Merge with step 1 of the multiplexing plan (2-3 GPU-h) rather than running both.
The run holds `requests.log` per session id, so no new telemetry is needed for the first pass; the three numbers the multiplexing plan asks for (queue wait, import ms, tier VRAM share by ordinal after a switch) are the new fields to add if missing.

## Sources

* Repo: `docs/prefix-cache.md`, `docs/design/memory-single-copy-and-elastic-state.md` C.4-C.6, T8/T9, `docs/experiments/multiplexing-feasibility.md`, `docs/experiments/plan-faster-than-strata.md` (6g), `docs/e2e-run.md` 7, `docs/deploy.md` (workers), `docs/roofline.md`, `engine/strata/docs/BATCHING.md`, `docs/e2e-data/*-trace.csv`, `docs/e2e-data/codex-compare/compare.csv`, `scripts/e2e/codex/{run-codex.sh,config.toml.tmpl,mock_responses.py,tasks/nestng-crm/task.md,compare/cmp_codex_job.sh}`; code: `crates/context/src/geometry.rs`, `crates/experimental-ref/src/kv_q8.rs`, `crates/cuda-driver/src/{qsa_mapped_journal/original_qsa_mapped_journal.rs,qsa_resident_index/qsa_resident_index_checkpoint_restore.rs,qsa_prompt_indexer.cu}`, `crates/engine-qwen35-cuda/src/qwen_forward/{session_original_prompt.rs,qsa_resident_device.rs,qsa_resident_device/resident_qsa_span_export_and_seal.rs,gdn_state.rs}`.
* Scripts added: `scripts/memory/kv_block_compress_sim.py` (synthetic block, writes planes for `zstd`), `scripts/memory/queue_gap_sim.py` (trace-driven queue model). The synthetic planes were run on `rnr5090` under `/data/leleka-e2e/prefill-latency/async-park-compression/` (6.8 MB, moved to `garbage/` afterwards, see `garbage/LOG.txt`).
* Public: OpenAI Codex documentation, subagents page (learn.chatgpt.com/docs/agent-configuration/subagents, formerly developers.openai.com/codex/multi-agent); third-party Codex multi-agent notes for `max_threads` / `max_depth` defaults (codex.danielvaughan.com, March 2026); lossless low-precision compression (Heilper and Singer, arXiv 2508.19263); KVComp (arXiv 2509.00579); speculative KV coding blog (fergusfinn.com/blog/kv-entropy-coder). Public figures are secondary sources and unverified against Codex 0.163.0.
