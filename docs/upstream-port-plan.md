# Porting plan: Strata upstream 41cf05a0 into the Leleka runtime

Source of the list: `docs/upstream-digest-2026-10-25.md` (ranked shortlist 1.1, defaults flipped 1.3, possible bugs of ours 1.4).
Owner's instruction (2026-10-25): take what upstream has, as a plan and actions, and try everything. Every item below is tried; an item is
**kept** only if it passes its gate, otherwise it stays behind a flag or is dropped with the numbers written here.

Rules for every item (AGENTS.md): no performance claim without a paired A/B on the same workload plus a quality result; synthetic and end-to-end
numbers reported separately; output-changing items are experimental flags until their own gate passes; the Original reference build stays the pinned
`stra169-ladder` (upstream builds are not a valid baseline, digest 1.3). The port is not bit-deterministic between processes (job 9n0: two runs of
the same build agree on 13.5 % of the rows, d_top1 p99 0.24, 0.65 % argmax flips), so "identical" claims need the run-to-run band as yardstick.

Gates: **U** unit/CPU test; **I** identity probe (kernel output bytes vs the old kernel, model-free); **R** replay A/B on the 5090 (`9e3` CRM capture,
paired arms in one process, 3+ repeats); **Q** teacher-forced agreement (`scripts/quality/q_tail_gate.py`, rule: p99, max and flip rate each <= 1.25x
the run-to-run control); **L** live Codex session.

## Phase 0: correctness, cheap, no GPU needed

| # | Item (upstream SHAs) | Action | Gate | Status |
|---|---|---|---|---|
| 0.1 | Control-token text in messages becomes real special tokens (`c16f31f8`, `98b7ea94`, `0d613031`) | swap `<think>`, `</think>` and the other control literals in message text (user, tool, system, assistant history, tool-call arguments, tool descriptions) for private-use marks before the template renders; after it encode those spans as plain text (`Tokenizer::encode` plain spans); the template's own markers stay special; same path for token counting | U (injection fixtures), L | **U done** (2026-10-25, native Windows `cargo test`: leleka-tokenizer lib 11 + marked 7 + fast_path 7 + oracle 3, strata-control 259 lib + 33 backend_worker_http, leleka-runtime lib 504, all green; the injection fixtures are in `crates/tokenizer/tests/marked.rs`, `responses.rs` tests and `backend_worker_http.rs`). `leleka_tokenizer::LiteralMarks` maps every type 3/4 literal to a plane-15 private-use mark (a forged mark is escaped); `render_request` marks instructions, message text, reasoning, call arguments, tool outputs, tool descriptions/schemas; the gateway's own `<tool_call>`/`<tool_response>` markers stay literal; `Tokenizer::encode_marked` is the one path for generation and `/input_tokens`; the text contract carries the marked string and `leleka-runtime` `prepare_prompt` reads it with `encode_marked`. Not done: `strata-desktop-core` (`runtime_gateway`, `runtime_tools`) still renders unmarked text; replayed assistant text keeps its marks too (a model-written `</think>` in history is replayed as text); an engine older than this change reads the marks as private-use characters. **L todo** (live Codex session) |
| 0.2 | `--dump-logits` header lies on native packs (`504579da`) | check every parity harness that compared against it | U | todo |
| 0.3 | Spec window / MTP drafts near the context end run past `max_cells` (`e85567b6`) | test the controller at `max_context - k` | U | **U done** (2026-10-26, server `rnr5090`, `cargo test --release`: `leleka-runtime` lib `original_spec_controller` + `original_serve_engine` 60 passed, `leleka-cuda-driver --features cuda-driver` lib 382 passed). Ours was not the upstream crash (the serve loop ended as length instead of "ran out of context") but had the same hole in two places: (a) `verify_commit` ended the request when `p + t > max_context` instead of taking the rows that fit (upstream generate.cpp `room`), losing up to 7 tokens at the end of a context, and the MTP chain drafted `mtp_t - 1` cells whatever the context had left (upstream `mtp.cpp`: `max_steps = min(.., max_cells - (p + a))`); (b) the driver refused a draft launch when `first + a + max_t - 1 > 262144` (`mtp_original_full_drafter.rs`, `mtp_original_full_round.rs`) although only draft 0 was needed: a request admitted at the edge (`n + max_new + 8 = 262144`, a window of up to 8 rows plus accept 7) died with `InvalidQwenShape`. Now: the window shrinks to `max_context - p` (no room = finished as context; a shrunk window is not observed by the adaptive policy), the chain is clamped to `max_context - (p + a)` through `set_draft_plan` and restored on the next round, `chain_end_within_cells` bounds the driver's chain loop, the staging checks bound what is staged (`first + max(rows, a + 1)`). Tests: `spec_windows_and_drafts_never_pass_max_context_at_any_distance_from_the_end` (max_t 2/4/6/8, k = 1..max_t+3 from the end, fixed / suffix / min_p / adaptive: no row or draft cell >= max_context, text = greedy of every row that fits), `a_window_near_the_context_end_takes_only_the_rows_that_fit`, `the_chain_is_shortened_near_the_end_and_restored_after_it`, `a_chain_clamped_by_one_request_is_restored_for_the_next`, `serve_request_to_the_context_end_stays_inside_the_cells_and_ends_as_context` (real engine over the fake port), `the_chain_stops_at_the_last_cell_that_exists` (driver). Mutation check: with the window shrink and the chain clamp removed, 5 of these fail. Not verified on a model (no GPU run: the driver check relaxation is exercised only by the pure helper test). Open: the MTP ring is fixed at `MTP_ORIGINAL_MAX_CELLS` = 262144 cells while `leleka_context::geometry::MAX_CELLS` is 524288: a 512K context cannot draft past cell 262143 (not changed here) |
| 0.4 | PLE `gather_batch` matches prefetched rows by position (`36381540`) | test reordered and duplicated keys on our async PLE reader | U | **U done, ours is not affected** (2026-10-26, server, `cargo test --release`: `leleka-model-format` lib `ple_reader` 27 passed, `leleka-runtime` lib `kar_ple_cache` 5 passed, 2 ignored need the real archive). Upstream's bug is in its `PleTable::gather_batch` fast path, which compared the prefetch slot list with the requested token list position by position and re-read the rows of a reordered or duplicated batch (a second ticket; the bytes were right, the read was wasted). Ours has no such matching: `PleReader::issue` returns a `Ticket` that owns its output buffer (slot `i` = request row `i`; `plan_reads` records one `Use` per request slot, duplicates included) and the row cache is keyed by row id; the per-token path (`ple_issue`/`ple_collect`, `original_window_ple`) pairs a token with its own ticket, and the KAR PLE GPU cache (`kar_ple_cache.rs`, `lookup_rows`) is a `RowMap` keyed by row id. Pinned by `ple_reader::tests::prefetched_keys_are_matched_by_row_never_by_position` (the upstream cases: ordered, permutation, subset, duplicates, duplicate prefetch, missing key, extra prefetch, none, over the window, window overflow, plus out-of-range rows; cache 0 / 8192 rows, inline / threaded; every slot equals the byte oracle, tickets collected out of order, a row already fetched is not read again, a batch never reads more than its distinct rows) and `kar_ple_cache::slot_tests::rows_are_matched_by_row_id_never_by_position_in_the_chunk` (swapped, reversed, shifted, repeated, subset and mixed known/new chunks keep each row in its slot). No code change |
| 0.5 | Conversation/prefix cache edge cases (`8824e217` cancelled between windows loses the restored conversation; `940011da` full cache drops instead of evicting; `aece46db` 1-token prompt with spec) | tests on the prefix store and serve loop | U | todo |
| 0.6 | Callback-thread affinity (`0e20d9ae`, `c08fd902`): one no-op host callback before the host thread pins itself; claimed 142.8 -> 207.8 tok/s on a 5090 + 9950X | check our host functions (`compute_drain`, DMA staging); microbench the callback latency on the server | R | todo |

## Phase 1: numerical robustness

| # | Item | Action | Gate | Status |
|---|---|---|---|---|
| 1.1 | q8_1 scale/sum overflow becomes NaN (`2b726ba6`, `f6601bf8`, `7a0e3023`, `e372d4ff`) | port the clamps to our sealed quantizers (`q8_1_store`, `native_quantize_q8_1`, SwiGLU quantizer, `gr_q8_*`) and regenerate the PTX; probe with extreme activations | I, Q | todo |
| 1.2 | NaN guard with self-healing, prompt retry after a non-finite window (`f332a855`, `894f133b`; `STRATA_NAN_GUARD=1`) | non-finite detection on the window logits, re-read from the last good checkpoint; port to the serve loop | U, L | todo |

## Phase 2: decode speed, bitwise (no change of output)

| # | Item | Action | Gate | Status |
|---|---|---|---|---|
| 2.1 | sm_120 bitwise decode set (`SIDE_MIXER=2`, `ATTN_DAILY`, `GR_UP75`, `GR_DOWN_TG=1`, `GU_SWIGLU`; interleaved MMVQ 2-4 columns; `ba2c2d5f`, `94104176`, `75afe3f4`, `ffac97f7`, ...) | compare each against our chain kernels / MMVQ; port what is not already ours | I, R | todo |
| 2.2 | #783 decode series and F7 ports (multi-token router, float4 combine, fused per-head RMSNorm+RoPE, batched K/V append, exact-T GDN, MTP catch-up skipping rejected rows, late shared-expert fork, multi-block argmax) | diff the list against `docs/chain-kernels.md`; port the missing | I, R | todo |
| 2.3 | CPU expert rows (`2a669f3c`, `79376a27`, `16c4da94`, `5ece068f`): router accumulators in registers, Q5_1/Q8_0 down-row dots, 512-bit gathers, default worker count | copy job into `crates/native-cpu-expert` | U, R | todo |
| 2.4 | Bitwise prefill kernels (`4e69f974`, `c675f5b7`, `5f843a92`): GDN 3 value heads per thread, quantize each token's MoE input once, `DEQUANT_WIDE` | port the prefill kernels | I, R | todo |
| 2.5 | QSA top-k at long context (wide kernel past 135K cells, cluster top-k on sm_90+; `586367cb`, `d05d26e9`, `6ef23b89`) | compare with our `qsa_late`; keep the better | I, R | todo |
| 2.6 | WSL KV host copy pinned with `cudaHostRegister` (`c41c0ebb`) | laptop only | L (laptop) | todo |

## Phase 3: output-changing, experimental flags (each needs its own quality gate)

| # | Item | Action | Gate | Status |
|---|---|---|---|---|
| 3.1 | **Route tail skip** (`65268d99`, `b4e3407b`, `6ab541f6`, `55e2072c`): a missed expert that every token of a window routes at rank >= 7 is neither copied nor computed; claimed +10..20 % decode on 12-16 GB cards, +11.5 % on a 5090 (NVFP4) | port into the CPU-pool/stream path behind `LELEKA_ROUTE_TAIL_SKIP=N`, off at >= 90 % cached | R, Q (KL) | todo |
| 3.2 | Fused int8 prompt experts (`959e6c34`, `b1e0fdaa`): prompt +7/+5/+3 % at 4K/20K/98K | experimental prefill flag | R, Q | todo |
| 3.3 | PcieAuto (`pcie_frac` from the measured CPU speed), async tier by measurement, `ADAPT_LAG` (`aa7b0cb1`, `ab97f174`, `b18700c8`, `b437b8ea`, `d69424c9`) | compare with our DMA-mode share (0.45) and adaptive swaps | R | todo |
| 3.4 | Chunked GDN prompt recurrence (`0f78032f`), speculation extras (cost-aware window, probabilistic acceptance, DFlash2, lookup chain) | opt-in experiments | R | todo |

## Not taken (reasons in the digest)

Qwen3.6-35B-A3B path, Metal/SYCL/HIP-only changes, K8V4 streaming and elastic KV (`--kv-grow`; our serve path excludes K8V4), the installers and host app.
DeepSeek-V4.1 engine: separate plan after this one (digest part 2; needs the disk work already done on the server, `/data`).

## Order of work and where it runs

Phase 0 and 1.2 run on the laptop in WSL (tests) and are committed one by one on `claude/upstream-port`; GPU gates (R, I, Q) go through the server queue
(`~/work/gpu-runs/holder2/jobs`), one job per item, results appended to this table with the numbers and the decision (kept / flagged / dropped).
