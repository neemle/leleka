# Step ledger: every place where Leleka (LEL) loses to vanilla Strata (VANL), in pipeline order, request to decode

Owner rule (2026-11-09): every step where we lose is recorded, even 0.02 ms. A row is never dropped as "below noise", "under 1 %", "neutral" or "NO-GO because small". This file is the single register; the narrative and the measurements behind it stay in `docs/experiments/codex-compare-speed-gap.md` (cited as *gap doc*).

**Arms.** LEL = release package `leleka-0.1.0-17e372944279` (CUPTI `CL.1`: plus the lever 1 switches `ATTN_DAILY`, `GU_SWIGLU`). VANL = vanilla 0.2.6, tail skip and CPU prefill share off. Differences are LEL minus VANL: positive = we are slower. "ms/round" means per speculation round of the verify window; one round is 17.9 ms in LEL and 15.9 ms in VANL in the CUPTI window.

**Closing rule.** A row is `fixed` only with (1) a measured *section* delta of that very step (CUPTI window or PROFILE lines of the step, not the end-to-end A/B, which cannot see 0.05 ms), (2) identity (bitwise for non-lossy changes: `draftround-id.sh` top-16 logprob rows and draft trace; placement-class changes need the gate against the control placement), and (3) the end-to-end paired A/B of the whole set of fixes. Statuses: `open` (nothing done), `fixing` (code or run exists, closing evidence incomplete), `fixed`, `proved-equal` (measured equal, or measured in our favour: the sign is in the difference column).

**Owners.** `device` = verify graph and everything on the GPU (this register, session `hexagonal-44f3f4`); `hex-finish` = host, draft and prefill.

**Sources.** `CUPTI` = one 15 s window over replay request 29 (67k context), runs `/data/leleka-e2e/spd-gap/runs/cupti/{CL.1,CM.1,VANL}/win-r29.lct`, scripts `scripts/e2e/codex/speed/{cupti_layer_phases,cupti_doorbell_latency,cupti_verify_graph,cupti_stream_overlap,kernel_roles}.py` and `decode_rounds.py`. One window per arm: the greedy trajectories differ a little (hit mix, window width), so a per-kernel mean can carry the entry mix. `PROFILE` = the product's own `LELEKA_SERVE_PROFILE` lines (`runs/main/P`). `LOG` = engine logs of the replay cells. `ORCH` = figure given by the orchestrator session, not re-derived here.

**Order (owner rule 2026-11-09).** The ledger follows the request linearly, from the request into the engine, through prefill, to the decode round (draft, verify graph, accept, commit, publication of the tokens, next round). Work goes in this order: step N is closed (`fixed`, or `proved-equal` with a section measurement) before step N+1. Prefill and host are led by `hex-finish`, the decode part (verify graph, accept on the device, branch overlap, their streams) by `device`; both run in parallel, each in its own order. After each group of steps comes the end-to-end paired A/B of the group.

Row ids are stable (they are cited in `codex-compare-speed-gap.md` and in reports); the section decides the order, not the number.


## A. Request into the engine (HTTP and gateway, tokenizer, prefix cache)

No per-step figure exists for A1-A3; each is a `not measured` row that needs a section measurement before it can be closed.

| id | step | LEL | VANL | difference | source | owner | status |
| --- | --- | ---: | ---: | ---: | --- | --- | --- |
| A1 | request: HTTP, gateway and proxy time (code `pf_probe.py`) | probe pending (job `prefill-empty-request-probe-leleka`) | none: vanilla is not re-measured (owner 2026-11-09); the vanilla figure comes from its existing logs | the sum 'rest' per request is Q10: 22 ms against 32 ms | LOG | hex-finish | fixing (probe queued) |
| A2 | request: tokenizer and prompt assembly of a long prompt | probe pending (job `prefill-empty-request-probe-leleka`: long cached prompt minus tiny prompt) | not measured | n/a | none | hex-finish | fixing (probe queued) |
| A3 | request: prefix-cache lookup and import (code `request.resume`, `ctrl.begin_request`, `prefix.*`) | PROFILE `runs/dc1` (60 requests): `request.resume` 2.53 + `ctrl.begin_request` 0.60 + `prefix.import_session` 0.80 + `prefix.draft_resume_at` 1.05 + `prefix.mtp_kv_restore` 0.61 + `prefix.layer_index` 0.38 = 5.97 ms per request | not measured | n/a (replay logs `cached_tokens`; import time only in `last_import_split`) | none | hex-finish | fixing (VANL from its existing logs; only if the LEL sum is larger, one run of the instrumented copy of vanilla gives the split) |
| Q10 | gateway, proxy, serialization ("rest" per request) | 22 ms | 32 ms | -10 ms | LOG | hex-finish | proved-equal (LEL ahead) |

## B. Prefill (chunks, expert ring and copies, refill, QSA, GDN, first token), then the hand-over to decode

| id | step | LEL | VANL | difference | source | owner | status |
| --- | --- | ---: | ---: | ---: | --- | --- | --- |
| Q8 | request time per output token, prefill + decode | 0.59 + 5.63 = 6.22 ms | 0.36 + 4.61 = 4.97 ms | +1.25 ms (decode +1.02, prefill +0.23) | LOG | both | open |
| Q1 | prefill: time per request at equal uncached tokens (code ladder `LELEKA_PREFILL_LOAN_TIERS`) | 726 ms | 431 ms | +295 ms. Ladder (`LELEKA_PREFILL_LOAN_TIERS=1`) paired on the sparse holder, n=5 blocks: -3.1 s per 30-request session +-0.5; <= 2048 new tokens -151 ms per request (faster in 19 of 19); n=10 in job `prefill-ladder-ab-pairs-6-10` | LOG | hex-finish | fixing (profile switch ready, commit after job `prefill-ladder-ab-pairs-6-10`) |
| Q2 | prefill latency by uncached tokens (< 64, 64-256, 256-1024, 1024-4096, >= 4096), median ms | 430, 530, 722, 1002, 4405 | 268, 292, 435, 715, 2184 | +162, +238, +287, +287, +2221 | LOG | hex-finish | open |
| Q3 | prefill throughput over uncached tokens | 930-1050 tok/s | 1460-1560 tok/s | -35 % | LOG | hex-finish | open |
| Q4 | prefill: fixed part of the chunk read (code `prefill.read`, 581 ms + 0.134 ms per token; 485 ms for 239 tokens) | 485-581 ms | whole prefill of that size class 292 ms | +193 and more | PROFILE | hex-finish | open: root cause found (see Q5) |
| Q5 | `moe.ring` in a small tail (72-80 % of the chunk, 48 layers x 7.4 ms, 355 ms for 238 tokens) | 355 ms | vanilla reads tails of up to 64 tokens through verify windows | +355 ms for the smallest tails. Root cause: `prompt_options` (`original_serve_stack_prefill_phase.rs`) sets `force_batched: true`; the planner already emits `PromptPath::Verify` actions for tails <= 64 tokens but the executor's `verify_window` hook (`original_prompt_executor_drop.rs:63`) is not implemented | PROFILE `prof-l5` | hex-finish | fixing (design pending) |
| B1 | prefill GDN and QSA stages of a small tail (per stage split) | `prof-l5/Q.1` has moe, moe.ring, gdn, qsa, input per chunk | none for vanilla | n/a | PROFILE | hex-finish | open |
| B2 | first token sampling and publication after prefill | not measured | not measured | n/a | none | hex-finish | open |
| Q6 | prefill: refill of the lent expert slots (code `prefill.refill`, 2,226 copy spans) | 137-140 ms per request | none | +138 ms; deferring it into the decode assembly (`LELEKA_REFILL_DEFER`): decode -0.92 % (CI -1.63..-0.21), end-to-end +0.56 % (CI -0.15..+1.27) | PROFILE, A/B `ab-l5v2` | hex-finish | fixing |
| Q7 | decode hand-over: graph assembly per request (code `decode.assemble`, graph re-recording per request: `record_all` 83 ms of 98-109 ms, nine graphs, 54-62 capture + 27-30 instantiate) | 98-109 ms per request | none (vanilla keeps its graphs) | +98-109 ms | PROFILE | hex-finish | fixing (code 278d67eeb, switch `LELEKA_DECODE_GRAPH_REUSE` off by default, identity and section delta pending): key, policy (`begin`/`end`), QSA owner loan in the journal, drafter release on retire and shared-expert pin are in and tested on the lifecycle fake; the stack does not keep the graphs yet, waiting on the speed session: handles instead of `&'a DeviceBuffer` in `original_verify_window_*` (the assembly borrows the stack) and the verify bank's `park`/`rearm`/`reseed`; design and scenarios `docs/experiments/decode-graph-reuse.md` |
| B3 | prefill: prefix-cache parking in the request path (code `prefix.export_kv` 19.0 + `export_index` 2.3 + `park_tail` 14.7 + `park_block` 6.5 + `after_prefill` 9.4 + `after_chunk` 0.7 + `after_decode` 12.5, mean per request) | 65.1 ms | vanilla parks the conversation (checkpoints) inside its own prompt time, not separable | n/a until the instrumented vanilla | PROFILE `runs/dc1` | hex-finish | fixing (code a88a77b25, switches `LELEKA_PREFIX_PARK_FAST=1` and `LELEKA_PREFIX_PARK_ASYNC=1`, both off by default, identity and section delta pending). Reading of the code: the seven listed spans are nested, not additive (`export_kv` and `export_index` sit inside `park_block` and `park_tail`, which sit inside `after_prefill`, `after_chunk` and `after_decode`), so the request-path total is `after_prefill` + `after_chunk` + `after_decode` = 22.6 ms, not 65.1 ms. FAST: one context drain per park instead of 12, K/V pages copied into unzeroed vectors, index rows take the device-read staging as the result (same bytes; compare `prefix.export_kv` and `prefix.export_index`, new `prefix.export_drain`; the sub-spans `export.copy_fast` and `export.index_copy_fast` replace `export.sync`, `export.alloc`, `export.copy`, `export.index_alloc`, `export.index_copy`). ASYNC (with `--prefix-cache-tail reply`): the `after_decode` part (12.5 ms) is taken after the terminal event of the request, before the prefix summary and before the next request, and reported on the line `DBG profile park_deferred` (sum the `request` and `park_deferred` lines for an equal-work comparison); the tail node is in the store before the next request exactly as before. Not deferred: `after_prefill` and `after_chunk` (the last page also holds cells the decode overwrites and the recurrent state the decode advances, so a later park gives other bytes). Not done: pooled buffers (the store retains the vectors) and threaded copies of the 12 layers |
| B4 | decode hand-over: tear-down of the request (code `decode.disassemble`) | 11.7 ms per request | none | +11.7 ms | PROFILE `runs/dc1` | hex-finish | open |
| B5 | host: admission of CPU work (code `cpu.admit`, 819 calls per request) | 43.2 ms per request | not measured | n/a | PROFILE `runs/dc1` | hex-finish | open |

## C. Decode round: summary, then draft, verify graph, accept, commit, publication, next round

Round-level totals first (they are the sum of the steps below).

| id | step | LEL | VANL | difference | source | owner | status |
| --- | --- | ---: | ---: | ---: | --- | --- | --- |
| R1 | round wall (graph start to start) | 17.864 | 15.886 | +1.978 | CUPTI | device | open |
| R4 | GPU idle over the round | 2.574 | 3.103 | -0.529 (busy 85.6 % against 80.5 %) | CUPTI | device | proved-equal (LEL ahead) |
| Q9 | round count: tokens per round | 3.59-3.66 | 2.95 | +0.64..+0.71 tokens per round (+22 %): our adaptive window pays +3.1 ms for +0.65 tokens | LOG | device | proved-equal (net +2.8 % decode, kept) |

## C1. Draft (chain from the previous commit to the verify window's tokens)

| id | step | LEL | VANL | difference | source | owner | status |
| --- | --- | ---: | ---: | ---: | --- | --- | --- |
| O9 | draft: chain steps and the host idle between them (code `LELEKA_DRAFT_CHAIN_PIPELINE`) | 0.272 ms per round (2.38 boundaries x 114 us) | idle inside the draft 0.52 ms on 4.5 streams (draft span at equal steps: 1.83 against 1.85) | +0.27 | ORCH | hex-finish | fixing: S1 `LELEKA_DRAFT_CHAIN_PIPELINE` (code `1ab37e408`, opt-in; all chain steps of a greedy draft with min_p 0 enqueued back to back, one drain, flags read once); package `pkg-s1`, identity and profile pair job `host-draft-chain-one-pass-identity`, paired A/B job `host-draft-chain-one-pass-ab` |
| O8 | draft: finite and q8 guard checks of the MTP ring (code `mtp_original_finite` 158.8 x 0.87 us, `mtp_original_q8_guard` 28 x 0.87 us per round, 186.8 launches) | 0.162 | none | +0.162 | CUPTI | hex-finish | fixing (code 306b39807, switch `LELEKA_DRAFT_CHECK_MERGE`, off by default; identity and section delta pending): S2' launches every run of ADJACENT checks of a draft step program as one `mtp_original_check_batch` (new sealed asset `mtp_original_check_batch.ptx`; each entry keeps its own buffer, count, kind and status word, so the status words are the separate launches' words). Per step 48 check launches, 3 runs (prefix guards after the GR block 5, tail after the MLP GR 5, tail after the shared gate and up 2): 12 launches become 3, 9 fewer per step, 36 per round at 4 steps (expect `mtp_original_finite` 158.8 to about 111 and `mtp_original_q8_guard` 28 unchanged per round (the merged runs hold finite checks only), plus about 12 `mtp_original_check_batch` launches, net 36 fewer; the upper bound of the gain is about 0.05 ms per round, no claim). Not done: moving a check across another command (deferral to the end of the chain): the checked buffers `qcur`, `r`, `xn`, `lo` are overwritten in place between their checks and the program has no write-set table, so it needs one first. Proofs: `cuda-model` `draft_check_batch` (the merged schedule expands to the separate one, and a NaN/Inf at the edges and middle of every buffer after every kernel leaves identical status words in a simulated step), driver tests on the real command lists, GPU test `check_batch_program_gpu` (`--ignored`, job `draft-check-merge-gpu-proof`) |
| K13 | draft chain role total (chain GR kernels, `mtp_*`) | 3.544 | 2.471 | +1.073 (includes the draft head and checks of R3 and O8; VANL books its draft in the shared GR kernels) | CUPTI role table | hex-finish | open (O8 `LELEKA_DRAFT_CHECK_MERGE` takes the adjacent checks out of this total once its section delta is measured) |
| O12 | draft: finish follows the window width (0.93 ms at T 3.0, 2.5 ms at T 6.2) | window price | | part of the +3.1 ms for +0.65 tokens per round | PROFILE | hex-finish | open |
| O2 | kernels outside big graphs | 630 | 147 | +483 | CUPTI | hex-finish | open |
| O3 | graph executions per round | 5.38 | 4.47 | +0.91 | CUPTI | hex-finish | open |

## C2. Verify graph: embed, 48 layers (mixer half, FFN half), final write and head

Structure first, then the layer steps in graph order: embed (R7), mixer half (V3 and the kernels in it), FFN half (V2/V4 and the kernels in it), tail (R8).

| id | step | LEL | VANL | difference | source | owner | status |
| --- | --- | ---: | ---: | ---: | --- | --- | --- |
| V1 | streams in the verify graph | 1 | 11 | wall time with two or more streams active: 0 against 2.03 ms | CUPTI | device | fixing |
| R2 | verify graph GPU span | 13.561 | 11.743 | +1.818 | CUPTI | device | open |
| V9 | verify graph kernel time sum | 13.349 | 13.728 | -0.379 (VANL runs kernels concurrently: its span is shorter than its sum) | CUPTI | device | proved-equal (LEL ahead) |
| V8 | launches per verify graph | 2061 | 2098 | -37 | CUPTI | device | proved-equal (LEL ahead) |
| R5 | verify graph launch call (host) | 1.485 | 1.509 | -0.024 | CUPTI | device | proved-equal (LEL ahead) |
| R6 | idle inside the verify graph (2052 gaps against 1193 per round, mean 0.1 us) | 0.213 | 0.119 | +0.094 | CUPTI | device | open |
| R7 | first doorbell after graph start (embed, first layer mixer) | 0.132 | 0.117 | +0.015 | CUPTI | device | open |
| V3 | mixer phase (`add_hits` end to next doorbell) | 6.366 | 5.963 | +0.403 | CUPTI | device | fixing |
| V3a | GDN gates and gate projection on side streams (`LELEKA_SM120_SIDE_MIXER=1`, existing, off) | mixer 5.913, round 17.508 (`CM.1`) | mixer 5.963 | section delta mixer -0.453, round -0.356; mixer phase now equal to VANL | CUPTI | device | fixing (identity `spd-sqid1`, A/B `spd-sm1` queued/running) |
| V3b | QSA indexer chain and query chain on side streams (`LELEKA_SM120_SIDE_QSA`, code `0c30105d4`, off) | in line | 0.509 ms of overlap with the main stream (main+qsa) | not yet measured; VANL mixer phase is already matched by V3a | CUPTI (VANL) | device | fixing (window `spd-sqw`, identity `spd-sqid1`) |
| K6 | attention role in total (norm/RoPE, appends, scores, top-k, resolve, chunk, merge, gate) | 1.357 | 1.125 | +0.232 | CUPTI role table | device | open |
| K1 | attention decode chunk (`leleka_qsa_decode_chunk_daily` 18.3 us, 12 per graph) against `attn_chunk_kernel_pre75` (17.1 us) | 0.220 | 0.206 | +0.014 | CUPTI | device | open |
| K2 | indexer block scores (`leleka_qsa_decode_scores` 14.2 us against `block_scores_multi` 17.1 us) | 0.170 | 0.205 | -0.035 | CUPTI | device | proved-equal (LEL ahead) |
| K3 | block top-k cluster (17.3 us against 18.0 us) | 0.208 | 0.216 | -0.008 | CUPTI | device | proved-equal (LEL ahead) |
| K4 | KV miss copy / copy kernel (11.1 us against 11.6 us) | 0.133 | 0.139 | -0.006 | CUPTI | device | proved-equal (LEL ahead) |
| K5 | KV resolve (7.8 us against 8.4 us) | 0.094 | 0.100 | -0.006 | CUPTI | device | proved-equal (LEL ahead) |
| K7 | GDN role in total (step, conv, ab, commit) | 0.914 | 0.759 | +0.155 | CUPTI role table | device | open |
| K7a | GDN step/norm in the verify graph (`verify_gdn_step_norm_multi` 6.1 us against `gdn_step_norm_multi` 6.2 us, but 36 against 30.9 launches) | 0.220 | 0.191 | +0.029 | CUPTI | device | open |
| K7b | GDN alpha/beta (`chain_gdn_ab_multi` 36 x 8.5 us against `gdn_ab_multi` 22.9 x 10.5 us plus the rest) | 0.307 | 0.344 | -0.037 | CUPTI | device | proved-equal (LEL ahead) |
| K12 | dense projections, lm head, MMVQ/MMVF role (`head_n*`, `bf16_f32_mmvf_multi`) | 3.892 | 4.589 | -0.697 | CUPTI | device | proved-equal (LEL ahead) |
| S1 | `ATTN_DAILY` (decode attention) | on since lever 1 | on | paired decode +1.85 % with S2 (CI excludes zero), identity PASS (teacher-forced, 2057 of 2057 rows); no section delta of its own | gap doc lever 1 | device | fixing (needs a CUPTI section delta) |
| S3 | `SIDE_MIXER=2` | GDN part off by default, QSA part not ported before `0c30105d4` | on | V3a, V3b | CUPTI | device | fixing |
| S8 | `MMVQ_IL` (2-4 and 5-8 columns) | not ported | on | estimate 0.10-0.40; CUPTI role K12 shows our dense projections faster by 0.70 in total | upstream plan | device | open |
| S10 | batched K/V append and indexer append | per row (`verify_qsa_append_analytic` 138 x 1.04 us, `mtp_original_append` 49 x 1.6 us) | batched (`append` 12 x 3.0 us, `kv_append_q8` 14.6 x 2.2 us) | estimate 0.05-0.10 | upstream plan, CUPTI | device | open |
| V2 | FFN phase (doorbell to `add_hits` end) | 6.600 | 5.293 | +1.307 | CUPTI | device | open |
| V4 | doorbell to first routed expert (gate/up) start, us | 27.6 | 15.0 | +12.6 us x 48 = +0.60 ms | CUPTI | device | fixing |
| V4a | shared expert on a side stream, forked after the doorbell, joined before the combine (`LELEKA_SM120_SIDE_SHARED`, code `255159a89`, off) | 27.6 us before the first expert | 15.0 us | section delta pending (`spd-sqw` window `CE.1`) | CUPTI | device | fixing |
| V4b | routed experts on their own branch (VANL: plan wait, VRAM experts, `fetch_blobs`, CPU wait, `add_hits` on a side stream; main stream does the shared expert and the next norm) | all on the capture stream | branch | rest of V2 after V4a, not yet known | CUPTI | device | open |
| V4c | norms and hyper-connection reads (`gr_norm_split`, `gr_down`, `gr_up`) as separate branches | main stream | main stream (VANL does not branch them; a layer's `gr_*` chain stays on the main stream) | no structural difference; kernels in K8..K10 | CUPTI | device | proved-equal |
| V5 | flag waits on the CPU leg (`verify_wait_flag_ge` 96 x 26.9 us + `chain_wait_copy_i32` 48 x 5.4 us against `wait_flag_ge` 144 x 8.1 us) | 2.836 | 1.160 | +1.676 | CUPTI | device | open |
| V6 | PCIe fetch and CPU-row hand-over (doorbell, mapped copies, `fetch_blobs`, `add_hits`, `rebase_ptrs`) | 0.488 | 2.109 | -1.621 | CUPTI | device | proved-equal (LEL ahead) |
| V7 | V5 + V6, the whole miss-leg handling | 3.324 | 3.269 | +0.055 (+0.17 by an earlier count of the same sets) | CUPTI | device | open |
| K11 | routed experts in the verify graph, role total (gate/up/SwiGLU, down) | 2.507 | 2.484 | +0.023 (entry mix differs; at equal entry counts LEL is faster: `window_moe_down_20` 13.6 us with 40 entries against 17.4 us, `sm120_moe_gu_swiglu_22` 12.3 us with 50 entries against 26 us with 40) | CUPTI | device | open |
| K15 | hit tally `add_hits` (48 x 1.2 us against 48 x 1.3 us) | 0.059 | 0.063 | -0.004 | CUPTI | device | proved-equal (LEL ahead) |
| S2 | `GU_SWIGLU` (routed expert gate/up + SwiGLU + q8_1) | on since lever 1 | on | as S1 | gap doc lever 1 | device | fixing (needs a CUPTI section delta) |
| S7 | sub16 routed-expert kernels beyond `GU_SWIGLU` | warp-per-row | sub16 | estimate 0.20-0.35; the CUPTI pair K11 does not show LEL slower, so this must be re-measured by kernel before any work | upstream plan | device | open |
| S11 | float4 combine | not ported | `combine_k10_vec4` 50.6 x 1.2 us | estimate 0.05-0.10 | upstream plan | device | open |
| K8 | hyper-connection down (`chain_gr_down_t2w8_nb4` 11.1 us against `gr_down_staged` 11.5 us) | 1.063 | 1.112 | -0.049 | CUPTI | device | proved-equal (LEL ahead) |
| K9 | hyper-connection up (`chain_gr_up8` 8.5 us against `gr_up75` + `gr_up_multi` variants) | 0.817 | 0.877 | -0.060 | CUPTI | device | proved-equal (LEL ahead) |
| K10 | hyper-connection split (`chain_gr_split` 96 x 3.1 us against `gr_norm_split` 97 x 2.9 us) | 0.299 | 0.280 | +0.019 | CUPTI | device | open |
| S4 | `GR_DOWN_TG` | 9.7 us (`chain_gr_down_t2w8_nb4`) | 18.4 us | -8.7 us | gap doc | device | proved-equal (LEL ahead) |
| S5 | `GR_UP75` (hoisted row loads) | partial | on | estimate 0.05-0.10 | upstream plan | device | open |
| K14 | small kernels (norms, PLE, copies, sampler) | 0.049 | 0.253 | -0.204 | CUPTI role table | device | proved-equal (LEL ahead) |
| R8 | tail after the last layer's `add_hits` (final write, head, argmax) | 0.463 | 0.373 | +0.090 | CUPTI | device | open |
| S9 | `HEAD_MIX_MULTI` | not ported | on | estimate 0.06-0.10 | upstream plan | device | open |

## C3. Accept (verdict of the window on the device) and the hand-over to the next draft

| id | step | LEL | VANL | difference | source | owner | status |
| --- | --- | ---: | ---: | ---: | --- | --- | --- |
| O7 | accept to draft: host chain from the end of the verify graph to the first draft kernel (code `finish_window`, `verifier_head_after_drain`, `validate_completed_logits`, commit enqueue, `launch_draft`) | CUPTI `CL.1`, per round, from the end of the verify graph: 5.6 us compute-stream sync returns; 8.3-14.9 two `cuLaunchKernel` (`verify_clear_status`, `verify_scan_logits`); 14.2-22.6 `cuStreamSynchronize`; 23.1-38.1 `cuMemcpyDtoH` (4 B); 38.3-39.4 `cuCtxSynchronize`; so the logits finite check is 3 syncs + 1 DtoH + 2 launches = ~34 us; then commit `cuGraphLaunch` (182 kernels, call 107 us under CUPTI) and the draft round graph `cuGraphLaunch` (168 kernels, 138 us under CUPTI); first draft kernel `mtp_full_copy_i32_from_mapped` at median 292 us. PROFILE (no tracer, `runs/dc1`, 13,530 rounds): `drv.head` 0.033 + `drv.commit_enqueue` 0.005 + `draft.launch` 0.019 + `mtp.launch_record`/`stage_enqueue` 0.015 = ~0.07 ms of host time | VANL `win-r29`: graph end, then `cudaGraphLaunch` of a 12-kernel graph (22 us call) and of a 74-kernel graph (101 us call), first kernel at median 21.7 us, no logits scan kernels | CUPTI +0.27 ms; PROFILE host 0.07 ms | CUPTI, PROFILE | hex-finish | fixing: (1) the 34 us logits check goes to the device (speed session's agent); (2) the rest of the CUPTI gap is graph-launch call time, which grows with the node count (182 + 168 kernels in LEL against 12 + 74 in VANL) and which the tracer inflates (PROFILE shows 0.005 and 0.019 ms for the same calls), so it cannot be read as host time without a tracer-free measure: next, GPU-event stamps under `LELEKA_SERVE_PROFILE` (verify end, draft round graph start); (3) the draft already does not wait for the commit event (`draft_after_commit` off), so no ordering change is open there |

## C4. Commit (accepted-prefix graph, GDN replay, QSA tail restore, re-append, PLE history)

| id | step | LEL | VANL | difference | source | owner | status |
| --- | --- | ---: | ---: | ---: | --- | --- | --- |
| S6 | `COMMIT_BATCH` + state-only GDN commit (commit graph 158 kernels, 0.463 ms) | not ported | on (`gdn_step_commit_layers` 0.9 per round, 0.095 ms) | estimate 0.25-0.35 | upstream plan, CUPTI | device | open |
| O11 | commit graph (158 kernels, `verify_gdn_conv_commit` 36 x 1.7 us) | 0.463 | 0.095 (`gdn_step_commit_layers`) | +0.37 (S6) | CUPTI | device | open |
| O10 | fused commit (`LELEKA_DRAFT_FUSED_COMMIT`) | measured | | -0.024 | ORCH | hex-finish | fixing |

## C5. Publication of the tokens, host work and syncs around the round

| id | step | LEL | VANL | difference | source | owner | status |
| --- | --- | ---: | ---: | ---: | --- | --- | --- |
| R3 | verify end to next verify start (draft, commit, host, CPU-leg join) | 4.304 | 4.144 | +0.160 | CUPTI | hex-finish | open |
| O4 | API calls per round | 207 | 20 | +187 | CUPTI | hex-finish | open |
| O5 | copies per round (count, MB) | 121 (71.5 MB) | 12 (23.6 MB) | +109 copies, +47.9 MB | CUPTI | hex-finish | open |
| O6 | syncs per round (count, host time) | 27.8 (2.468 ms) | 89 (0.926 ms) | -61 syncs, +1.542 ms of host sync time (overlapped with GPU work: R3 is only +0.16) | CUPTI | hex-finish | open |
| O13 | host work around a group (split 3, spans 2, publish plan 6, open and zero 5 us; 48 groups) | 0.8 | not measured | n/a | PROFILE | hex-finish | open |
| O1 | kernels per round | 2691 | 2245 | +446 | CUPTI | hex-finish | open |

## C6. Between rounds and requests: expert tier (hit rate, placement)

The tier adapts every 4 rounds and survives across requests.

| id | step | LEL | VANL | difference | source | owner | status |
| --- | --- | ---: | ---: | ---: | --- | --- | --- |
| H1 | VRAM hit share in the replay | 90.8 % | 92.8 % | -2.0 points; 28 % more misses | LOG | device | open |
| H2 | VRAM hit share weighted by decode time in real sessions | nestng-crm 91.38 %, ttt 92.68 % | 92.41 %, 93.38 % | -1.03 and -0.70 points; at most 0.57 ms per round per point, so up to 0.59 and 0.40 ms per round | LOG | device | open |
| H3 | short requests (< 600 tokens) hit share | 86.9 % | 89.9 % | -3.0 points (up to 7 in single requests) | LOG | device | open |
| H4 | expert slots | 12,192 | 12,575 (+3 %) | -383 slots; variant H (reserves 130 / 500 MiB, about +190 slots): VRAM share +0.44 points, ms/round -0.44 (-2.19 %, CI -3.55..-0.83), tokens per round -1.69 %, decode +0.51 % (CI -0.19..+1.20), end-to-end +1.06 % (CI -0.38..+2.50) | A/B `ab-l3v2` | device | fixing (placement-class: needs the gate against the control placement) |
| H5 | adaptive tie order (equal-gain swaps share the cap across layers, `LELEKA_ADAPT_TIE_SPREAD`, `9d130fd38`) | low layer first | | run `spd-xa/xb` queued | gap doc | device | fixing |
| H6 | tier knobs: adapt every 2, 192 swaps, decay 0.85, margin 1.0 (`spd-w1..w5`) | 4, 96, 0.7, 1.5 | same policy | runs queued | gap doc | device | fixing |
| H7 | first rounds of a request see an unadapted tier | | | not isolated | gap doc | device | open |
| H8 | CPU expert compute per expert (2 MB) | 39 us (52 GB/s) | 44 us | -5 us | PROFILE | hex-finish | proved-equal (LEL ahead) |

## Counts

Computed by `scripts/e2e/codex/speed/ledger_counts.py` (2026-11-09): 86 rows.

| status | rows | device | hex-finish | both |
| --- | ---: | ---: | ---: | ---: |
| open | 52 | 28 | 23 | 1 |
| fixing | 14 | 12 | 2 | 0 |
| fixed | 0 | 0 | 0 | 0 |
| proved-equal | 20 | 18 | 2 | 0 |

Nothing is `fixed` yet: the closing rule needs a section delta, identity and the set A/B for the same row, and no row has all three.


## Order of work in the device part (linear in the graph; step N closed before step N+1)

The device part starts at the verify graph; the draft (C1) and the host (C5) belong to `hex-finish`.

1. C2, structure: V1 closes when V3a, V3b, V4a and V4b are closed.
2. C2, mixer half in graph order: V3a (GDN branch; A/B `spd-sm1`, identity `spd-sqid1`), V3b (QSA branch; window `CN.1`, A/B `spd-sqn`), then the kernels of the half: K1, K6, K7, K7a, S1, S8, S10.
3. C2, FFN half: V4a (shared expert; window `CE.1`, A/B `spd-sqe`), V4b (routed-expert branch), V5, V7, K11, S2, S7, S11, then K10, S5 and the tail R8, S9.
4. C3 accept (O7), C4 commit (S6, O11).
5. C6 hit rate and tier placement (device side: H1..H7).

Each step is closed with: section delta (CUPTI of that step), identity, and the end-to-end paired A/B after the group.

## U. Upstream fixes and small wins after the pin (checked 2026-11-09 against `strata-upstream/main`, reference only, `engine/strata` untouched)

Owner rule: small upstream wins (+0.3..0.5 %) are taken too. "VANL" here is vanilla 0.2.6; upstream items dated after it are wins on top of vanilla, not gaps against it. Each row says whether we have the analogue, then the closing evidence needed.

| id | step | LEL | VANL / upstream | difference | source | owner | status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| U1 | prefill: GDN recurrence as a chunked scan on tensor cores (code `STRATA_GDN_TC`, upstream commits `8c2a84694` opt-in 2026-10-26, default `6858c919c` 2026-11-07 with `STRATA_GDN_CONVL2=2`) | present behind an off-by-default switch (`LELEKA_PREFILL_GDN_TC`); the default prompt GDN kernels stay the sealed Original ones (`leleka_prefill_gdn_rec` / `_kh`); the pinned `engine/strata` (0.1.50) has no `GDN_TC` either | upstream 0.2.9: prompt +4.4 % at 4K, +5.5 % at 16K, +5.7 % at 32K; **lossy**: first-token KL mean 0.0019, max 0.0125; engine gates it at run time (compute capability >= 8, one SM per value head, shared memory) | not a gap against VANL 0.2.6 (it has no `GDN_TC`); a possible win of about 5 % of prefill | upstream commit message | hex-finish | fixing (code c5a8b7794, switch `LELEKA_PREFILL_GDN_TC`, experimental/lossy; parity, quality gate and section delta pending): sealed asset `gdn_prefill_tc.cu` (prep + scan, 99-KB split plan, two value tiles per head on the 5090), runs of >= 128 tokens on sm_120, scratch = the idle dequantization scratch (no extra VRAM); not bitwise by design, the gate is `docs/quality-gate.md` (first-token KL / q_tail_gate / logprob envelope); checks: ignored GPU test `gdn_tensor_core_scan_stays_within_the_gate_of_the_sequential_recurrence` (1e-4), then the quality gate, then section delta = `gdn` stage per chunk of the prefill profile at 4K/16K/32K; no speedup claimed |
| U2 | prefill: batched PLE post-ops (code `STRATA_PLE_BATCH`; upstream `78316c8df` 2026-11-02 turns it off for an engine built with CUDA 12.8 on cc 12.0: illegal memory access in `native_ple_postops_batch_snap`) | we run the PLE of a prompt chunk batched (`OriginalPromptDevice::apply_ple`, `ple_batch_ffi`, `ple_batch_queue`); our sealed PTX is ISA 9.2 = CUDA 13.2 and the deploy refuses a driver older than 595 (`docs/deploy.md`), the production RTX 5090 host runs driver 595.99 / CUDA 13.2 | upstream: with CUDA 13.0 the batch is ~23 % faster prompts, so only the 12.8 toolchain faults | same hazard does not apply (no 12.8 build exists in our chain); the batch is already on | source read | hex-finish | proved-equal (we have the fast path and not the faulting toolchain); no work |
| U3 | prefill: MMQ row table over-read by the stream-k fixup (code `ids_identity`; upstream `f225844d1` 2026-11-05, class E correctness) | same structure: `ids_identity` is `T*K` entries exactly (`original_prefill_layout.rs:330`, `a.rows("ids_identity", t, K, 4)`), read by the same ggml `mul_mat_q_stream_k_fixup` (`mmq_original_formats_fixup.cu`); upstream needs `T*K + roundup(T, J) + J` entries (J = 8..128). It stays inside the arena today because `bounds_dev`, `grp_gu`, `grp_d` follow it in the same allocation, so the over-read lands in a neighbouring span and the skipped writes never use it | upstream faulted (Xid 31) when the exact table ended a 2 MiB page | latent: not a fault with the current layout, would become one if the order of the `Common` spans changes or `mmq_any` spans end the allocation | source read | hex-finish | fixing: margin `roundup(T, 128) + 128` entries added (`original_prefill_layout/mmq_identity.rs`, unit test of every readable index; always on, class E, no switch); identity (prompt logit digests equal) pending in the batched identity job |
| U4 | verify: flag B stays behind queued copies (upstream `40849df0a` 2026-11-05, P1.1, class E) | `OriginalVerifyGpuPlan::raise_after_staging` (`plan_phases.rs`): a plan with a PCIe source queues the flag behind the staging copies on the copy stream even when the plan is empty (`stage_pcie`, then `raise_after_copies`), the copy-kernel mode and the no-source case raise at once. The upstream hazard (an empty plan raising the one counter early while an earlier layer's or the other token group's uploads are still queued) can only occur in the no-source branch if a window mixes groups with and without a source; not shown to happen | upstream: counter jumped past a layer whose bytes had not landed | unknown; needs the check in the file owned by the speed session | source read | device | proved-equal (speed session, 2026-11-09): flag B is a monotonic ring word; a group with a PCIe source raises it behind the staging copies, one without a source or with the copy kernel raises it from the host at once; groups are never mixed in the product (`pcie_num > 0` is fixed once per round, `decode_parts.rs:209`); pure function `flag_b_route(copy_kernel, has_source)` with a truth table added on their branch, behaviour unchanged |
| U5 | verify: adaptive-copy range covers the whole round (upstream `40849df0a`) | different implementation: adaptive swaps are planned and applied in `original_serve_residency` (`adapt_swaps` cap 96 per round, `swap_tie_order.rs`); no serial/pipelined split with `lo/hi/bi` ranges exists in the Rust port | upstream: a pipelined round that drained early marked only an earlier round's range resident, so other swaps were lost (slot held the new expert, table still named the old one) | analogue not found; the resident marking of a drained round needs a read-through | source read | device | proved-equal (speed session, 2026-11-09): a swap is `Queued` until `complete_swaps` after `wait_swaps`/`poll_swaps` marks it `Filled`, and the slot search requires `Filled`, so a slot is resident only after its copy landed |

## Job names (GPU queue stubs and result directories)

Naming rule (owner 2026-11-09): `<area>-<what it measures>-<arm or step>`, in words; areas `prefill-`, `host-`, `draft-`, `memory-`. Result directories under `/data/leleka-e2e/prefill-latency/runs/` carry the same name. Jobs that already ran keep their old name; the map is old to new.

| old name | new name (job stub, queue entry and result directory) | what it measures | row |
| --- | --- | --- | --- |
| `pf-ab4` | `prefill-ladder-ab-pairs-6-10` | paired A/B of the prompt loan ladder against shipped, pairs 6-10, sparse holder | Q1 |
| `pr-lel` | `prefill-empty-request-probe-leleka` | empty-request probe on LEL: tiny prompt, cold, cached long prompt | A1, A2, A3 |
| `pr-prof` | `prefill-prefix-park-subspans-profile` | profiled replay with the sub-spans of the prefix-cache export (sync, allocation, copy) | B3 |
| `s1-id1` | `host-draft-chain-one-pass-identity` | identity and host-span pair, draft chain in one pass against sequential | O9 |
| `s1-ab1` | `host-draft-chain-one-pass-ab` | paired A/B n=10, draft chain in one pass (ms per token, task time) | O9 |
| `pr-prof` (then `prefill-prefix-park-subspans-profile`) | `prefill-prefix-park-identity-and-profile` | replaces the sub-span profile job: identity of parking FAST/ASYNC against shipped (A, PF, PA) and the profiled pair (AP, PFP, PAP), package `pkg-s3` (commit `7a549b68e`) | B3, U3 |
| `s1-ab1` (then `host-draft-chain-one-pass-ab`) | `host-draft-switches-group-ab` | the one paired A/B of the group of host/draft switches (chain pipeline + check merge + parking fast) against shipped, n=10, package `pkg-s4` | O9, O8, B3 |
| (new) | `draft-check-merge-gpu-proof` | GPU test `check_batch` (batched guard against separate launches, NaN/Inf in every buffer) | O8 |
| (new) | `host-draft-switches-identity` | replay hashes and draft trace lines equal with X (group), the check merge alone (MT), shipped (DT) | O8, O9, B3 |
| (new) | `prefill-gdn-tensor-core-parity-gpu` | GPU tests: tensor-core GDN scan against the sequential kernel (gate 1e-4) and kernel timing; package `pkg-s5` | U1 |
| (new) | `prefill-gdn-tensor-core-logit-gate` | lossy gate: teacher-forced `night5-long-256k`, 240 tokens by top-16 logprob, shipped against `LELEKA_PREFILL_GDN_TC=1` (A/A floor), Original envelope via `q_tail_gate.py`; test binary `dt/rt-pf7` | U1 |
| (new) | `prefill-gdn-tensor-core-profile` | `gdn` stage per chunk, shipped (AP) against tensor-core scan (GTP), replay of 30 requests | U1 |
| `pr-van` | removed | empty-request probe on VANL; vanilla is not re-measured (owner 2026-11-09) | A1-A3 |
