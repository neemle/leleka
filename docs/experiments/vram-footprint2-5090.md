# 5090 fixed VRAM footprint, second pass: two buffers the serve path holds and never reads (claude/slots-footprint2)

Date 2026-10-30. RTX 5090 (32,110 MiB seen by CUDA), frozen corpus, upstream ranked profile, product budget 31,299 MiB. Base = `main` 221801b3.
Labels: M measured in the run named, E estimate, U unverified. Companion of [vram-footprint-5090](vram-footprint-5090.md) (first pass: dense slabs, planner against the Context budget, opt-in alias and reserve).

## 1. Result (M: ledger runs, not a speed result)

| item | where | VRAM freed | expert slots | kind |
| --- | --- | ---: | ---: | --- |
| the digest-pinned MTP pack's expert bank (707,788,800 B) uploaded by `MoeWeightCache::new`, while the product (`--mtp-rt-dir`) loads the draft layer from the RT directory and streams its own copy (`original_mtp_rt_bank`, 675 MiB) | MoE arena stage | 676 MiB driver (also 403 MiB less host `avail` at that stage) | | not held when `rt_directory` is set |
| the 12 `QsaIndexKeyCache` mirrors (32 MiB each) of the legacy host-canonical QSA path (`qsa_index.rs`, `QsaPrior`), allocated at construction | dense stage | 408 MiB driver | | allocated by the first `select` of a layer; the serve path never calls it |
| total | | **1,084 MiB** (free before the cache 23,633 -> 24,717 MiB) | **11,568 -> 12,144 (+576, 12 quota steps of 48)** | |

`LELEKA_FOOTPRINT_LEGACY=1` restores both allocations (main's behaviour): it is the A/B baseline and the rollback. Default OFF (not held).
Vanilla Strata 0.2.6 keeps 12,575 slots: the remaining slot gap is 431 (it was 1,007).

Sources: ledger run of main's engine code `runs/slots2/ledger-bin-speedtrain3` (job `slots2-ledger`) and of this branch `runs/slots2/ledger-footprint2` (job `slots2-ledger-fp2`), both `LELEKA_VRAM_LEDGER=1`, one 2-turn session.

| line of the log | main code | this branch |
| --- | ---: | ---: |
| `DBG vram after embedding, output, kar, dense, moe arena` free MiB | 25,727 | 26,811 |
| `DBG vram after prompt executor and draft` / `before cache` free MiB | 23,633 | 24,717 |
| `expert cache N slots` | 11,568 | 12,144 |
| `DBG vram after expert tier` free MiB (reserve 700 + 300, plus the quota remainder) | 1,055 | 1,015 |
| `DBG vram decode after assemble` free MiB (the lowest the card had) | 547 / 543 | 507 / 503 |
| prompt path borrows | its last 2,236 slots | its last 2,227 slots |

The decode-time free VRAM stays above vanilla's 315 MiB; the reserve policy is unchanged.

## 2. How they were found (M)

The first pass could only say that "prompt executor + MTP drafter" held 2,094 MiB against vanilla's 835 MiB for the MTP layer. The per-call-site ledger (`LELEKA_VRAM_LEDGER=1`, bea07c3d) run on the server splits it:

| stage (main) | MiB | site |
| --- | ---: | --- |
| prompt executor + MTP: MTP RT bank experts | 675.0 | `original_mtp_rt_bank` / `stream_experts` (needed: the drafter) |
| | 399.0 | 12 QSA resident K/V pools, `QsaPromptKv::new` (needed: decode reads the resident window) |
| | 384.0 (408 driver) | 12 `OriginalQsaResidentIndex` (the serve path's index keys; needed) |
| | 214.2 | `original_mtp_draft_head` (draft vocabulary rows; needed) |
| | 128.1 | `OriginalQsaPromptDevice` scratch (prompt-only; not moved) |
| | 110.7 | MTP RT bank dense roles |
| | 50.2 | `OriginalGdnPromptDevice` (prompt-only; not moved) |
| | 34 + 23 + 11 + ... | MTP ring state, full forward, prefill |
| MoE arena cache (944 driver) | **784.1 (802 driver)** | `MoeWeightCache::upload` from `new` -> `assemble_mmq`: pack expert bank 675 + pack dense roles 109 |
| dense weights (4,038 driver) | **384.0 (408 driver)** | `QsaIndexKeyCache::new` |

Reading the code: `OriginalServeStack::open` builds the MoE cache first (its `new` uploads the pinned pack when the binding has an MTP layer), then, when `config.rt_directory` is set, `select_rt_mtp`
builds the executor and the draft layer from the RT directory without touching `moe` (`retain_original_mtp_weights` is the only reader of the pack's expert bank and is called only on the pack-driven branch).
The pack's DENSE roles are still read in the rt mode: `record_original_draft_kv` takes the ten prefill matrices from `moe.mtp_matrix`, so they stay (109 MiB). The key mirror's only callers are `qsa_index.rs` `qsa_select` (the host
canonical `QsaPrior` scalar path); the serve QSA layers go through `ResidentQsaLayer`.

## 3. Kind of change, gates

* Both removals change no value any kernel reads. At an EQUAL slot count the engine is bit-identical with and without them: job `footprint2-id.sh` (static tier, `EXPERT_SLOTS=8000`, RT directory set in every process, replay of the 256k capture, top-16
  logprobs per row) must report 0 flips and max |dlogprob| 0. It did (section 5.2).
* With `EXPERT_SLOTS=auto` the freed VRAM becomes 576 more resident experts, which moves expert placement: GPU-resident experts round differently from the CPU's (`bench/results/2026-09-27-cache-parity`). That is the PLACEMENT class, gated by the relative
  criterion of `/data/leleka-e2e/decode/notes.md` (<= 1.5x the control deviation, flips <= 2.8 %, >= 1000 rows), not by bit-identity. That gate has NOT been run for the larger cache (U).
* The pack-driven draft (no RT directory: laptop profile, replay without `LELEKA_ORIGINAL_SERVE_RT_DIR`) is unchanged: the bank is still uploaded there.

## 4. Paired A/B

Job `footprint2-ab.sh`: one binary (`dt/bin-footprint2`, code 1a993970), arms `fp2-base-noseed` (`LELEKA_FOOTPRINT_LEGACY=1`) and `fp2-new-noseed`, 3 pairs interleaved with the order alternated, seed OFF, upstream profile, 5 turns to ~245k, guards: final turn
>= 200k input tokens, turn-5 `window.ple` < 5 ms. Results: section 5.1.

## 5. Measurements

### 5.1 Paired A/B, `runs/footprint2-ab` (job `footprint2-ab`, 2026-10-30 22:09-22:27Z, server uptime ~11 h, same boot for all six runs)

Six VALID runs (final-turn input 246,885 / 247,062 tokens, turn-5 `window.ple` 0.16-0.19 ms), order base new new base base new, pair k = runs 2k-1 and 2k. Same binary; only `LELEKA_FOOTPRINT_LEGACY=1` differs. Seed OFF, auto slots.

| arm (3 runs each) | slots | tok/s T1..T5 (mean of 3) | all-turn | tokens/round T1..T5 | ms/round T1..T5 (decode wall / rounds) |
| --- | ---: | --- | ---: | --- | --- |
| fp2-base (legacy footprint = main) | 11,568 | 136.1 140.3 148.5 137.4 141.8 | 140.8 | 2.08 2.04 2.22 1.91 2.04 | 15.24 14.56 14.91 13.88 14.36 |
| fp2-new (this branch) | 12,144 | 131.9 137.9 156.0 143.9 146.8 | 143.3 | 2.04 1.98 2.17 1.88 2.03 | 15.47 14.38 13.94 13.04 13.84 |

Pairs (all-turn tok/s, new against base): -0.35 %, +2.75 %, +2.86 %; mean **+1.75 %** (min -0.35, max +2.86); per-turn mean difference -3.1, -1.7, +5.1, +4.7, +3.6 %.
Lowest free VRAM of a run: 539-541 MiB (base), 499 MiB (new).

Reading it (M for the numbers, E for the reading):

* ms/round, the quantity the change acts on, falls in turns 3-5 by 1.0, 0.8 and 0.5 ms (-6.5, -6.1, -3.6 %) and is within +-0.25 ms in turns 1-2; the all-turn mean is 14.59 -> 14.13 ms (-3.2 %).
* tokens/round differs by 1-3 % between the arms in every turn (2.04 against 2.08 in turn 1, in all three new runs 2.04): the cache holds more experts, GPU- and CPU-computed experts round differently, so the greedy text and the draft acceptance differ. That is the placement class
  and it moves tok/s independently of the round time; it is why turns 1-2 read lower in tok/s although their ms/round does not rise. The three runs of an arm do not give a confidence interval; the spread of tok/s inside an arm is 1-8 % in turns 3-5.
* The mechanism is visible in the per-window lines (`DBG window`, windows 20+ of each request, 3 runs per arm; `entries` and `experts` are what the CPU pool computed in a window, `pcie_experts` what was copied over PCIe, `pool` the wait for the pool; base -> new):

| turn | CPU-pool entries | CPU-pool experts | PCIe experts | pool wait ms | window total ms |
| --- | --- | --- | --- | --- | --- |
| 1 | 42.0 -> 37.7 | 37.9 -> 34.1 | 19.9 -> 17.6 | 4.93 -> 4.51 | 12.96 -> 12.61 |
| 2 | 37.1 -> 32.4 | 34.3 -> 30.1 | 17.5 -> 14.2 | 4.35 -> 3.92 | 12.61 -> 12.26 |
| 3 | 42.8 -> 33.5 | 37.1 -> 29.9 | 21.0 -> 15.7 | 4.55 -> 3.82 | 13.09 -> 12.44 |
| 4 | 32.6 -> 25.6 | 29.4 -> 23.4 | 15.0 -> 10.6 | 3.53 -> 2.98 | 12.08 -> 11.60 |
| 5 | 34.1 -> 26.4 | 30.2 -> 23.5 | 14.6 -> 10.0 | 3.59 -> 2.99 | 12.38 -> 11.96 |

Not claimed: parity with vanilla (it stays at 151-174 tok/s and 10.1-11.4 ms/round in the earlier series; this series ran ours at 131-163 tok/s, and vanilla was not run beside it). Not measured: quality of the larger cache by the relative criterion (U), TTFT (the lent slots and the refill are unchanged: 2,227 against 2,236 lent slots).

### 5.2 Identity at an equal slot count, `runs/footprint2-id` (job `footprint2-id`, 2026-10-30 22:27-22:48Z)

One test binary (`dt/rt-footprint2`), replay of the 256k capture `night5-long-256k` (5 requests, 48 forced decode tokens each), static tier, `EXPERT_SLOTS=8000` (10,368 slots after the per-layer quota in both processes), seed OFF, `LELEKA_SPEC=4`, RT directory set, top-16
logprobs per row; process `idLegacy` with `LELEKA_FOOTPRINT_LEGACY=1` (free VRAM before the cache 23,639 MiB), `idFp2` with the defaults (24,723 MiB, the `footprint:` note present). Each process ran two arms.

| comparison (`q_pair`, 353 forced rows) | identical | different | argmax flips |
| --- | ---: | ---: | ---: |
| legacy, arm1 against arm0 (A/A floor) | 353 | 0 | 0 |
| footprint2, arm1 against arm0 (A/A) | 353 | 0 | 0 |
| footprint2 against legacy, arm0 | 353 | 0 | 0 |
| footprint2 against legacy, arm1 | 353 | 0 | 0 |

`q_tail_gate` of each process: 240 rows, d_top1 and dmax16 all 0.0000, 0 flips, PASS. So the two removals change no logprob of any forced row at an equal slot count (bitwise; 353 rows is a bitwise check, not the 1,000-row relative-criterion gate).
The relative-criterion gate for the larger auto cache (12,144 slots) has not been run.

## 6. What is left of the slot gap (E)

| lever | VRAM | slots | status |
| --- | ---: | ---: | --- |
| prompt-path token table aliased onto the native embedding's host mapping (as vanilla) | 324 MiB | +166 | exists (`LELEKA_PROMPT_EMBED_ALIAS=1`), experimental, drafter gather latency not measured |
| decode reserve 300 -> 130 MiB | 170 MiB | +87 | exists, opt-in; decode free would be 337 MiB (vanilla runs at 315) |
| the pack's 109 MiB dense roles next to the RT directory's 111 MiB copy | 109 MiB | +56 | not done: the prompt-path draft-KV recording reads the pack's, equality of the two copies is not shown |
| QSA prompt scratch (128 MiB) and GDN prompt device (50 MiB) carved from the lent slots instead of held | 178 MiB | +90 | not done; every lent MiB is refilled after each prefill |
| quota remainder (the table is `layer * quota`) | up to 93 MiB | up to +48 | not done |
