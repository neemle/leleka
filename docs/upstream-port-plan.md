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
| 0.1 | Control-token text in messages becomes real special tokens (`c16f31f8`, `98b7ea94`, `0d613031`) | swap `<think>`, `</think>` and the other control literals in message text (user, tool, system, assistant history, tool-call arguments, tool descriptions) for private-use marks before the template renders; after it encode those spans as plain text (`Tokenizer::encode` plain spans); the template's own markers stay special; same path for token counting | U (injection fixtures), L | todo |
| 0.2 | `--dump-logits` header lies on native packs (`504579da`) | check every parity harness that compared against it | U | todo |
| 0.3 | Spec window / MTP drafts near the context end run past `max_cells` (`e85567b6`) | test the controller at `max_context - k` | U | todo |
| 0.4 | PLE `gather_batch` matches prefetched rows by position (`36381540`) | test reordered and duplicated keys on our async PLE reader | U | todo |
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

## Rows 2.1 / 2.2: what upstream has that our window does not (diff list, 2026-10-26; no implementation)

Method: read the resulting upstream code (`engine/strata`, commit `41cf05a0`) against our chain kernels (`crates/cuda-driver/src/chain_window.cu`, `docs/chain-kernels.md`) and the sealed Original window kernels,
which are the OLD upstream pin (so the old pin has none of `sub16`, `up75`, `down_tg`, `SIDE_MIXER`, `COMMIT_BATCH`, `HEAD_MIX_MULTI`, `SH_FORK`, `native_qsa_rms_norm_rope`). Every gain below is an
**estimate** from our own per-family microseconds (ledger section 5, `docs/chain-kernels.md` 2.4; chain 12.6 ms and round about 25 ms per 4-row window on the 5090), not a measurement; upstream's own
numbers are claims on other hardware (RTX PRO 5000, sm_86 cards). Nothing here was run. Re-sealing PTX (sm_120 and `ptx-sm86`) is a fixed extra cost for every item marked "seal".

| Item (upstream switch) | Our status | Estimated gain per window | Effort | Numerics |
|---|---|---|---|---|
| `GR_DOWN_TG=1` | HAVE, better: `chain_gr_down_t2w8_nb4` (9.7 us against the Original's 18.4 us at T=4) | none | - | - |
| multi-token router, multi-token GR read/write | HAVE: the old pin already batches them; our chain GR is the better one | none | - | - |
| `HEAD_MIX_MULTI` (one multi-token head-mix launch instead of 5 kernels per token, `verify.cpp` 301-316, 2327-2345; ours: `plan_head_mix`, `original_verify_window_gr.rs:622`) | MISSING | 60-100 us (0.5-0.8 % of the chain); the chain GR kernels already take T tokens, maybe no new PTX | S | bitwise (verify byte for byte) |
| `COMMIT_BATCH` + state-only GDN commit (`verify.cpp` 2646-2700, `verify_kernels.cu` 180-215, 1067-1087, 1160-1170; ours: `verify_gdn_conv_commit_kernel` + the full `verify_gdn_step_norm_multi_kernel` per layer, `original_verify.rs:331-336`, commit graph 158 kernels, 0.463 ms) | MISSING | 250-350 us per ROUND (1.0-1.4 % of the round), on the critical path between rounds | M, seal | bitwise (`gdn_parity`) |
| `ATTN_DAILY` (`qsa_decode_attn.cu` `attn_chunk_kernel_pre75`, `reduce12`, `attn_merge_v2`: 16 shuffles instead of 60, 2 cells per step) | MISSING: ours is the literal old kernel (`leleka_qsa_decode_chunk`, `qsa_native_decode.cu:81`); `chain_qsa_decode_chunk` only hoists loads and measured slower | 140-235 us (1.1-1.9 %): 30-50 % of the 470 us chunk | M, seal | bitwise |
| cluster argmax / top-k (`sampler.cu`, sm_90+) | MISSING (our greedy argmax: one block per token, 79 us per window; draft sampler 38 us, `row_top_prob` 36 us) | 120-160 us per round (0.5-0.8 %); N/A on sm_86 | S-M (`cuLaunchKernelEx` inside capture), seal | bitwise |
| `SIDE_MIXER=2` + `SH_FORK_LATE` (GDN a/b gates and the indexer chain on side stream 1, the gate projection and QSA query chain on stream 2, events inside the captured graph) | MISSING: our window is one stream, no cross-stream edge | 300-700 us (2.4-5.5 % of the chain); the 5090 has 170 SMs and our kernels are small-grid; upstream claims -1.2 % (A4000) / -2.3 % (3060) | L (side streams + event capture in `OriginalCapture`, keep the QSA journal in order); no seal | bitwise (scheduling only) |
| `GR_UP75` (interleaved reductions, tail dot over 4 rows) | PARTIAL: `chain_gr_up8/16` already hoist the loads | 50-100 us (0.4-0.8 %) | S, seal | bitwise |
| batched K/V and indexer append (`kv_q8.cu:193`, `native_qsa_indexer.cu:269,300`) | MISSING (one row per launch, `original_verify_window_qsa.rs:530`) | 50-90 us (0.5 %) | M, seal; keep the streamed host-mirror semantics | bitwise |
| float4 combine (`native_moe.cu` 66-93; the fused `combine_k10_vec4_hits` is HIP-only) | MISSING | 30-50 us (0.3 %) | S, seal | bitwise |
| 16-lane sub-warp expert kernels + `GU_SWIGLU` (`iq_kernels.cu` `native_gu_multi_kernel<..SUB16>` 1864, `row_dot_80_sub16` 1561, `launch_gu_swiglu`; ours `window_moe_gu_*`/`window_moe_down_*` are the old warp-per-row kernels, `chain_swiglu_quant_kernel` fuses SwiGLU with the quantizer only) | MISSING / PARTIAL | 200-350 us (1.6-2.8 %): the old kernel idles half the lanes on the third pass; no upstream number | L (a 5.7k-line file, per-format parity), seal | bitwise (claimed) |
| `MMVQ_IL` interleaved MMVQ, 2-4 and 5-8 columns (`native_mmvq.cu` 2979-3175, `q8_1_il.cuh`; tables only for IQ4_XS, Q4_K, Q5_K, Q6_K, Q3_K; the 5-8 column table is sm_120-only) | MISSING (we run the old exact `head_n*_t*` kernels) | 100-400 us (0.8-3 %); bounded by dense 2,250 us against a floor of ~2,000; larger at T >= 5 where the old kernel falls back; which of our dense weight types the tables cover is unknown | L, seal | bitwise (claimed, `mmvq_il_parity`) |
| fused per-head RMSNorm+RoPE (`native_rope.cu` 69-125, 175-245) | MISSING (split_q, rms, rope: 7 launches against 3) | ~40 us (0.3 %) | S-M, seal; must match the sealed `--use_fast_math` pair bitwise | bitwise (verify) |
| exact-T GDN a/b | PARTIAL (`chain_gdn_ab_multi_kernel` hoists weights across 96 warps) | 50 us or less | S, seal | bitwise |
| MTP catch-up skipping rejected rows (`mtp.cpp` 73-79, 1580) | MISSING | 20-80 us per round (0.1-0.3 %) | M | gate it (not claimed bitwise) |
| `ONE_TOKEN_COMMIT` | MISSING | about 0 at 3.06 tokens per round (only T=1 windows) | M, seal | bitwise |

Ranking by estimated gain per effort: (1) `HEAD_MIX_MULTI`, (2) `COMMIT_BATCH` + state-only GDN commit, (3) `ATTN_DAILY`, (4) cluster argmax, (5) `SIDE_MIXER=2` + `SH_FORK_LATE` (the largest single item, L),
(6) `GR_UP75` delta, (7) batched appends, (8) float4 combine, (9) sub16 experts + `GU_SWIGLU` (L), (10) `MMVQ_IL` (L), then the rest.
Measure first, all model-free (nothing needs a model load): the T distribution and T=1 share of the live windows (`docs/e2e-data/945*`: decides `MMVQ_IL` 5-8 columns and `ONE_TOKEN_COMMIT`); a per-kernel sum of the
72 GDN commit kernels from the job 9062 trace (bounds `COMMIT_BATCH`); a `chain_probe gr`-style shape for the head mix at T = 1..8 (byte-compare the per-token chain against the staged multi read);
`tools/chain-probe/qsa_prof.cu` extended with upstream's `attn_chunk_kernel_pre75` + `attn_merge_v2` against `leleka_qsa_decode_chunk` (cold weights, our 64-cell grid); an `mb_pdl.cu`-style two-branch graph for
the overlap bound of `SIDE_MIXER` / `SH_FORK` (a/b-sized kernels beside a qkv-sized MMVQ on 170 SMs); upstream's `decode_cluster_parity --bench` on 248,320 logits; `window_moe_gu_16` / `window_moe_down_20`
against the sub16/sub8 kernels with random blobs, 30 groups, cold weights (gates the biggest item); `mmvq_il_parity --bench` on the 5090 with our shapes and T from 4 to 8.

## Order of work and where it runs

Phase 0 and 1.2 run on the laptop in WSL (tests) and are committed one by one on `claude/upstream-port`; GPU gates (R, I, Q) go through the server queue
(`~/work/gpu-runs/holder2/jobs`), one job per item, results appended to this table with the numbers and the decision (kept / flagged / dropped).
