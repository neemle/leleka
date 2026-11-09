# Step ledger, rows of the host/draft/prefill part (`hex-finish`)

The register itself is `docs/experiments/step-ledger.md` (branch `claude/speed-vs-strata-08143a`, owner session `hexagonal-44f3f4`); this file holds the rows of the part this branch (`claude/prefill-latency`) works, with the same
row ids, statuses and closing rule: a row is `fixed` only with a measured *section* delta of that very step, identity, and the end-to-end paired A/B. Owner rule 2026-11-09: no row is dropped as "below noise".
Work order: linear along the request, A (request into the engine), B (prefill), then the host rows of C (draft C1, accept C3, commit C4, publication C5).

Tools (server `/data/leleka-e2e/prefill-latency/tools`, repo `scripts/e2e/codex/prefill`): `pf_ab_job.sh` (paired A/B and identity on the replay, `PF_PKG`, `PF_CLIENT`), `pf_probe.py` (empty-request probe), `pf_van_probe.sh` (vanilla, holder-free window),
`replay_hash.py` (output hash per request).

## A. Request into the engine

Section measurement: the empty-request probe (`pf_probe.py`): two tiny prompts, one cold request of the recorded 67k body (one output token), five cached repeats of it, five tiny prompts, on our stack (`runs/probe/LEL`, plain `A` and profiled `AP`)
and on vanilla 0.2.6 (`runs/probe/VANL`, lossy off). Client wall and first-event time per request; our per-request host spans from `LELEKA_SERVE_PROFILE`. Jobs `pr-lel`, `pr-van` (queued behind `pf-ab4`).

| id | step | LEL | VANL | difference | source | status |
| --- | --- | ---: | ---: | ---: | --- | --- |
| A1 | HTTP, gateway and proxy time per request | probe pending | probe pending | | `runs/probe` | fixing (probe queued) |
| A2 | tokenizer and prompt assembly | probe pending (long cached prompt minus tiny) | probe pending | | `runs/probe` | fixing (probe queued) |
| A3 | prefix-cache lookup and import | `request.resume` 2.53 + `ctrl.begin_request` 0.60 + `prefix.import_session` 0.80 + `prefix.draft_resume_at` 1.05 + `prefix.mtp_kv_restore` 0.61 + `prefix.layer_index` 0.38 = 5.97 ms per request | not separable | | PROFILE `runs/dc1` (60 requests) | fixing (VANL by the probe) |

## B. Prefill

PROFILE of the 60 requests of `runs/dc1` (two boots, 30 requests of VANL nestng-crm-r2 each), mean per request: `prefill.read` 1582 ms, `prefill.refill` 139.9, `decode.assemble` 101.5 (`record_all` 85.2: capture 34.1, instantiate 21.1),
`decode.disassemble` 11.7, prefix-cache parking in the request path `prefix.export_kv` 19.0 + `export_index` 2.3 + `park_tail` 14.7 + `park_block` 6.5 + `after_prefill` 9.4 + `after_chunk` 0.7 + `after_decode` 12.5 = 65.1 ms, `cpu.admit` 43.2 ms (819 calls).

| id | step | LEL | VANL | difference | status |
| --- | --- | ---: | ---: | ---: | --- |
| Q1-Q3 | prefill per request, by size class, throughput | see the ledger | | the loan ladder (`LELEKA_PREFILL_LOAN_TIERS=1`) paired on the sparse holder, n=5 blocks per arm: **-3.1 s per 30-request session, +-0.5**; requests with at most 2048 new tokens -151 ms (faster in 19 of 19); more than 2048 new tokens -22 ms (not significant) | fixing (n=10 `pf-ab4`; profile switch `rtx5090-32g*.json` ready, not committed) |
| Q4, Q5 | `prefill.read` fixed part 485-581 ms; `moe.ring` 355 ms in a small tail | | vanilla reads tails of at most 64 tokens through verify windows (width 4) | **root cause**: `original_serve_stack_prefill_phase.rs` `prompt_options` sets `force_batched: true` ("the verify-window read of short prompts needs the verifier during the prompt phase"); the planner (`engine-core/src/prompt/prompt_options.rs`) already emits `PromptPath::Verify` actions and the executor has a `verify_window` hook (`original_prompt_executor_drop.rs:63`) that is not implemented. Design and implementation pending |
| Q6 | `prefill.refill` | 139.9 ms mean per request | none | the ladder refills 512/2048 rows instead of 8192: 20 ms against 137 ms for chunks that fit (ab3); `LELEKA_REFILL_DEFER` earlier: end-to-end +0.56 % (CI -0.15..+1.27) | fixing |
| Q7 | `decode.assemble` | 101.5 ms | none (vanilla keeps its graphs) | open |

## C1. Draft (host part)

| id | step | LEL | VANL | difference | status |
| --- | --- | ---: | ---: | ---: | --- |
| O9 | draft chain steps and idle between them | 0.272 ms per round (2.38 boundaries x 114 us, CUPTI `CL.1`) | idle inside the draft 0.52 ms (4.5 streams) | S1 `LELEKA_DRAFT_CHAIN_PIPELINE` (code `1ab37e408`, opt-in): all chain steps of a greedy draft with min_p 0 enqueued back to back, one drain, flags read once; step graphs `MtpChain` recorded without the flag resets | fixing (package `pkg-s1`, identity and profile pair `s1-id1`, paired A/B `s1-ab1`) |
| O8 | draft finite and q8 guard checks | 0.162 ms | none | S2' not started | open |
