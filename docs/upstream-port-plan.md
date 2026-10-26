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
| 0.6 | Callback-thread affinity (`0e20d9ae`, `c08fd902`): one no-op host callback before the host thread pins itself; claimed 142.8 -> 207.8 tok/s on a 5090 + 9950X | check our host functions (`compute_drain`, DMA staging); microbench the callback latency on the server | R | **not affected here, no speed claim**; kept as a defensive Linux-only warm-up (`LELEKA_CB_WARMUP=off` skips it); see Results |

## Phase 1: numerical robustness

| # | Item | Action | Gate | Status |
|---|---|---|---|---|
| 1.1 | q8_1 scale/sum overflow becomes NaN (`2b726ba6`, `f6601bf8`, `7a0e3023`, `e372d4ff`) | port the clamps to our sealed quantizers (`q8_1_store`, `native_quantize_q8_1`, SwiGLU quantizer, `gr_q8_*`) and regenerate the PTX; probe with extreme activations | I, Q | todo |
| 1.2 | NaN guard with self-healing, prompt retry after a non-finite window (`f332a855`, `894f133b`; `STRATA_NAN_GUARD=1`) | non-finite detection on the window logits, re-read from the last good checkpoint; port to the serve loop | U, L | todo |

## Phase 2: decode speed, bitwise (no change of output)

| # | Item | Action | Gate | Status |
|---|---|---|---|---|
| 2.1 | sm_120 bitwise decode set (`SIDE_MIXER=2`, `ATTN_DAILY`, `GR_UP75`, `GR_DOWN_TG=1`, `GU_SWIGLU`; interleaved MMVQ 2-4 columns; `ba2c2d5f`, `94104176`, `75afe3f4`, `ffac97f7`, ...) | compare each against our chain kernels / MMVQ; port what is not already ours | I, R | diff list below, nothing implemented |
| 2.2 | #783 decode series and F7 ports (multi-token router, float4 combine, fused per-head RMSNorm+RoPE, batched K/V append, exact-T GDN, MTP catch-up skipping rejected rows, late shared-expert fork, multi-block argmax) | diff the list against `docs/chain-kernels.md`; port the missing | I, R | diff list below, nothing implemented |
| 2.3 | CPU expert rows (`2a669f3c`, `79376a27`, `16c4da94`, `5ece068f`): router accumulators in registers, Q5_1/Q8_0 down-row dots, 512-bit gathers, default worker count | copy job into `crates/native-cpu-expert` | U, R | **3 of 4 sub-items do not apply to this model and these CPUs; worker plan ported opt-in**; see Results |
| 2.4 | Bitwise prefill kernels (`4e69f974`, `c675f5b7`, `5f843a92`): GDN 3 value heads per thread, quantize each token's MoE input once, `DEQUANT_WIDE` | port the prefill kernels | I, R | todo |
| 2.5 | QSA top-k at long context (wide kernel past 135K cells, cluster top-k on sm_90+; `586367cb`, `d05d26e9`, `6ef23b89`) | compare with our `qsa_late`; keep the better | I, R | todo |
| 2.6 | WSL KV host copy pinned with `cudaHostRegister` (`c41c0ebb`) | laptop only | L (laptop) | todo |

## Phase 3: output-changing, experimental flags (each needs its own quality gate)

| # | Item | Action | Gate | Status |
|---|---|---|---|---|
| 3.1 | **Route tail skip** (`65268d99`, `b4e3407b`, `6ab541f6`, `55e2072c`): a missed expert that every token of a window routes at rank >= 7 is neither copied nor computed; claimed +10..20 % decode on 12-16 GB cards, +11.5 % on a 5090 (NVFP4) | port into the CPU-pool/stream path behind `LELEKA_ROUTE_TAIL_SKIP=N`, off at >= 90 % cached | R, Q (KL) | **implemented, experimental, default OFF; +15.2 % decode on the 9e3 replay but the quality gate FAILS**; see Results |
| 3.2 | Fused int8 prompt experts (`959e6c34`, `b1e0fdaa`): prompt +7/+5/+3 % at 4K/20K/98K | experimental prefill flag | R, Q | todo |
| 3.3 | PcieAuto (`pcie_frac` from the measured CPU speed), async tier by measurement, `ADAPT_LAG` (`aa7b0cb1`, `ab97f174`, `b18700c8`, `b437b8ea`, `d69424c9`) | compare with our DMA-mode share (0.45) and adaptive swaps | R | todo |
| 3.4 | Chunked GDN prompt recurrence (`0f78032f`), speculation extras (cost-aware window, probabilistic acceptance, DFlash2, lookup chain) | opt-in experiments | R | todo |

## Results of the 2026-10-26 session (branch `claude/upstream-speed`, server `rnr5090`, RTX 5090 + Ryzen 9 9950X3D, driver 595.99.02, CUDA 13.2, test binary `rt-a1` sha256 `6e5bbc24...`, pinned Qwen3.8-Flash-Next IQ3_S pack + KAR level-2 PLE)

### Row 0.6 callback-thread affinity

* **Microbench (synthetic; job `upspeed-06-cbaff-micro`, upstream's `cuda_callback_affinity.cpp`, separate processes, 10 rounds interleaved):** the effect is real on this machine. Lazy creation after pinning: median **988-989 us** per callback (9 of 10 processes; one process 6.7 us). Warm-up before pinning: **1.7-6.8 us**.
* **Our code does not hit it.** (a) Flag B of `fetch_dma` is raised by `cuStreamWriteValue32` on Linux (`original_gpu_schedule_ffi.rs::raise_flag_after`; a host callback only with `LELEKA_PCIE_FLAGB=host`, the WSL default, or when the driver refuses the write), so the default 5090 decode launches no host function and the driver creates no callback thread. (b) With `LELEKA_PCIE_FLAGB=host` the callback thread exists but is created **before** the host thread pins itself: `publish_gpu_plan` of the first window group enqueues the host function before `DirectCpuPool::compute_group` pins the caller (`pin_caller`, CPU 0). Measured with a thread listing during decode (job `upspeed-06-threads`, 3 requests of 9e3, FLAGB default/host x warm-up off/on): host thread mask `0`, expert workers masks `1..15`, every driver thread (`cuda...`, `cuda-EvtHandlr`, and in the host-flag runs the callback thread, named after its creator) mask `0-31`; no callback thread on CPU 0 in any run.
* Decode tok/s of request 2 (9,556 tokens), two passes each, not a paired A/B: default/off 172.2, 174.5; default/on 173.2, 178.7; host/off 170.7, 173.9; host/on 168.4, 174.8. The mechanism is absent in both arms, so the 30-pass A/B was not run (it would measure noise).
* Kept: one no-op `cuLaunchHostFunc` + `cuStreamSynchronize` at the creation of the first stream (Linux only; Windows CPU sets are per thread), so a later change of the call order cannot reintroduce 1 ms callbacks. A guard, not a speed-up. Not verified: WSL (laptop route A), where flag B is a host callback by default.

### Row 3.1 route tail skip (`LELEKA_ROUTE_TAIL_SKIP=N`, EXPERIMENTAL, default OFF, output changing)

Port: `split_group_tail` (`original_serve_residency.rs`). A missed expert (not resident, valid id) whose best rank over all entries that route it is >= N gets kind -2: not in the GPU plan, not staged over PCIe, not computed by the CPU pool, row zero (the CPU writes zeros for every entry it does not own), route weights not renormalised; skipped experts leave the miss count before the PCIe share is rounded. Off when at least `LELEKA_ROUTE_TAIL_SKIP_MAX_CACHED` (90) percent of the experts are in VRAM (21.5 % are here, so it is ON). Router ids are sorted by descending probability (`router_top10.cu`), so slot = rank as upstream. Unit tests in `original_serve_residency` (11 pass on the server). Replay arms: `+tailN` suffix of a `LELEKA_SPEC_ARMS` entry (in-process pass-level A/B), `!tailN` flag of a `LELEKA_REPLAY_ARMS` entry (per stack).

* **Speed, end to end (job `upspeed-31-ab-9e3`; one process; live CRM session capture 9e3, 24 requests, 34,443 recorded tokens per pass, teacher forced; auto tier 9,100 slots per layer, adapt-every 2, `LELEKA_CHAIN=all`, adaptive window @ 0; one warm-up pass, then 3 repetitions x 2 arms, arm order rotating):** A (skip off) **167.00** tok/s (passes 166.93 / 166.89 / 167.17, sd 0.15, 95 % CI +-0.38) against B (skip 7) **192.38** (192.36 / 192.32 / 192.45, sd 0.07, CI +-0.17). Paired gain **+15.2 %** (15.23 / 15.24 / 15.12, sd 0.07). Rounds per pass 8,744 against 8,648; the skip removed about 1.01 M entries per pass of about 19 M (roughly 44 % of the entries the CPU and PCIe tiers would otherwise serve). **n = 3 per arm, not 30**: the queue was shared (the job started 3 hours after submission) and the pass-to-pass sd is 0.1 %, far below the effect; the job was stopped after the third repetition. Not measured: the 256k-class capture 9w2 (job `upspeed-31-ab-256k` was prepared, never reached the GPU and was removed from the queue); a 12-16 GB card (laptop commands are in `docs/windows.md`).
* **Quality (jobs `upspeed-31-q-auto` and `-ctl`; teacher forced along the 9e3 recording, first 16 requests, 32,331 rows, top-16 log-probabilities, static auto tier, seed off, arms G = skip off and T = skip 7 in one process, control = the same reference with another chunk cut (4096); `scripts/quality/q_tail_gate.py`):**

| | d_top1 p99 | d_top1 max | argmax flips |
|---|---|---|---|
| control (chunk cut, rounding noise) | 0.3995 | 3.37 | 470 (1.45 %) |
| skip 7 against skip off | **1.0050** | **5.81** | **895 (2.77 %)** |
| limit (1.25 x control) | 0.499 | 4.22 | 1.81 % |

**FAIL on all three** (and outside the Original envelope 0.22 / 0.43 / 2.8 % for p99 and max). A +15 % decode gain that costs 2.5x the p99 deviation of rounding noise stays an experimental flag: **not to be enabled in any profile**. Not tried: rank 8 or 9 (fewer experts skipped), the 2048-slot tier (`upspeed-31-q-2048`, never ran), a downstream answer-quality check. Upstream's own gate was KL 0.003-0.006 on other packs; ours is another pack and another measure, the numbers are not comparable.

### Row 2.3 CPU expert rows

The four upstream changes were checked against what our crate runs (`crates/native-cpu-expert` is Rust; its `.cpp` files are references):
1. router accumulators in registers (`router_dot`): used only by the router lookahead, which is opt-in (`LELEKA_CPU_POOL_LOOKAHEAD=on`) and only over file-mapped experts; it does not run in the 5090 decode.
2. Q5_1/Q8_0 down-row dots: our `DownFormat` is `Iq4Nl | Q2_0` and the IQ3_S pack's down matrices are IQ4_NL, so no row would use them.
3. 512-bit gathers: upstream enables them only on GenuineIntel parts with AVX-VNNI (Alder Lake, Sapphire Rapids and later, `cpu_gather_fast`) and measured them slower on Zen 4. The 9950X3D is AMD and the laptop's i9-11900H (Tiger Lake, AVX-512 without AVX-VNNI) does not qualify either; our crate already has the opt-in `STRATA_IQ_GATHER`.
4. default worker count: **ported** as `pool_plan` (`plan_pool_workers`, upstream's mock-CPU test cases, cgroup quota, hybrid P/E counts; 7 tests pass on the server; `default_workers()` = 15 on the 9950X3D, equal to the stack's constant, so there is nothing to A/B on the 5090). Opt-in `LELEKA_CPU_POOL_PLAN=on`; on the laptop it would give 7 instead of 15 (8 of 15 workers have no core of their own there), unmeasured; commands in `docs/windows.md`.
No scalar-reference row tests were written because no row kernel changed.

### Rows 2.1 / 2.2
Diff list above; no implementation, nothing measured.

### Not verified / not done
The 30-pass A/Bs (3 repetitions for 3.1, none for 0.6 because the mechanism is absent), the 256k-class A/B, the 2048-slot quality gate, anything on the laptop GPU. `cargo build/test` was not run on this laptop (by instruction); all builds and unit tests ran on the server from a tarball of the worktree.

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
