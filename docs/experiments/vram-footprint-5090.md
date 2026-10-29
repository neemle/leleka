# 5090 fixed VRAM footprint: where ours spends 2.2 GiB more than vanilla, and what was reclaimed (claude/slots-footprint, STRA-245)

Date 2026-10-29. RTX 5090 (32 GB, CUDA reports 32,110 MiB, nvidia-smi 32,607 MiB), frozen corpus, upstream profile. Base = `claude/speed-train` 47d2d389 (`bin-speedtrain`).
Sources: `runs/speedtrain-ab/speedtrain-noseed-r3/inference.log` (ours, `DBG vram`, `DBG memory stage`, `leleka-memory` load ledger) and `runs/speedtrain-ab/v-def-r2/engine.log` (vanilla 0.2.6).
Labels: M measured in those logs, E estimate, U unverified. Nothing below is a performance claim; the A/B job is `scripts/e2e/decode/slots-footprint-ab.sh`.

## 1. Result

| item | commit | VRAM freed | expert slots | status |
| --- | --- | ---: | ---: | --- |
| driver rounding of the ~700 dense weight buffers (0.5-10 MiB each, 2 MiB granule): pack into 64 MiB slabs | 8c9748a3 | 688 MiB minus slab tails (E: 600-650) | +310 (E, +6 or +7 quota steps of 48) | default ON, `LELEKA_DENSE_SLAB=0` rolls back |
| decode reserve 300 -> 130 MiB (free at decode 563 -> 316 MiB; vanilla runs down to 315) | 981c7aad | 170 MiB | +87 (E, +1 or +2 steps) | OPT-IN since the first A/B (default stays 300): `LELEKA_ORIGINAL_SERVE_DECODE_RESERVE_MIB=130`, arm `slots-res130-noseed` |
| prompt-path token table aliased onto the native embedding's mapped host copy (a second copy sits in VRAM and in pinned RAM) | 521bfc91 | 324 MiB VRAM + 322 MiB pinned RAM | +166 (E) | EXPERIMENTAL, `LELEKA_PROMPT_EMBED_ALIAS=1`, own A/B arm and identity arm |
| per-call-site allocation ledger, low-water mark | bea07c3d | diagnostic | 0 | `LELEKA_VRAM_LEDGER=1` |
| cache sized against the Context budget as well as the card (fix of the failed first A/B, section 6) | next commit | 0 | 0 | default |
| total of the default reductions (slab; with the alias +166, with reserve 130 +87) | | about 0.55 GiB | about +290 (11,280 -> about 11,570) vs vanilla's 12,575 | slots are read from the log of the A/B arm |

Greedy identity: a slot count change moves expert placement, and GPU-resident experts round differently from CPU ones (`bench/results/2026-09-27-cache-parity`), so equal slot counts are the only
valid identity comparison. `scripts/e2e/decode/slots-id.sh` replays the 256k capture with a static tier and a fixed `EXPERT_SLOTS=8000` on the base and the new build and requires zero flips and
bitwise-equal top-16 logprobs. The slab and the alias move buffers only; the reserve moves the cache size only.

## 2. The account (M)

Ours, MiB, driver-seen (`dev driver`) against what the owners accounted (`dev acct`); free VRAM is `cuMemGetInfo`:

| stage | driver | accounted | driver minus accounted |
| --- | ---: | ---: | ---: |
| context before the stack opens (32,110 - 31,603 free) | 507 | | |
| token embedding table (prompt path, VRAM copy) | 324.0 | 322.1 | 1.9 |
| native head (Q5_K, 497 MiB) + native embedding (mapped host copy, 0 VRAM) | 506.0 | 497.3 | 8.7 |
| KAR PLE row cache | 64.0 | 64.0 | 0 |
| dense weights | 4,578.0 | 3,890.0 | **688.0** |
| MoE arena cache (stream-K workspace, prompt device buffers, group-bank modules) | 944.0 | 818.0 | 126.0 |
| prompt executor + MTP drafter (MTP bank 816, 12 resident QSA layers 401, prompt stage 264, ring, scratch) | 2,092.0 | 2,034.8 | 57.2 |
| fixed before the cache | 8,508 | 7,626 | **882** |
| free before the cache | 23,093 | | |
| expert cache, 11,280 slots (1.952 MiB each, 48 per quota step = 93.7 MiB) | 22,016 | 22,014 | 2 |
| free after the cache (reserve 700 + 300 = 1,000, plus 77 of quota rounding) | 1,077 | | |
| per-request verifier assembly at decode | 514 | | |
| free at decode (and the lowest the card ever had: nvidia-smi 31,548 of 32,607 used, every turn, 10 s samples) | 563 | | |

Vanilla (same card, same model): 24.77 GiB (25,364 MiB) free when it sizes the cache; weights 1,466 + 2,019 native projections = 3,485, MTP layer 835, native Q5_K head 497, token table in mapped
host memory (0); cache 12,575 slots (23.87 GiB) with 700 + 218 reserved; 389 MiB free after loading everything, 315 after the window captures.
Ours left 23,093 MiB free before the cache against vanilla's 25,364: 2,271 MiB less, which is the -1,295 slots.

What the 2,271 MiB is, as far as the logs tell (E where marked):

* 882 MiB (39 %) is not data: **the driver reserves more than was asked.** The 322.1 MiB token table took 324.0, a 3 MiB buffer takes 4 MiB on the laptop (`scripts/dev/alloc-granularity-probe.py`:
  4 KiB..1 MiB take their size, 3 MiB takes 4, 2.5 MiB takes 4). Allocations above 1 MiB are rounded to a multiple of 2 MiB; ~700 dense matrices lose about 1 MiB each. The parity audit listed the 688 MiB of the
  dense stage as "unaccounted"; it is this. The whole 882 MiB is a mix of that rounding (dense, MoE arena buffers, the 36 GDN mirrors of 3 MiB each) and module residency (E: the group-bank kernels).
* 324 MiB (14 %) is a second copy of the token table. `OriginalPromptEmbedding::load` and `OriginalNativeOutput::load(.., true)` both stream `GlobalRole::TokenEmbedding` (the same IQ4_XS tensor,
  248,320 rows x 1,360 B); the second one is already a pinned host mapping the decode gather reads over PCIe (`shmem +321.9 MiB`). Vanilla keeps one.
* 64 MiB: the KAR PLE row cache; vanilla keeps PLE in RAM.
* about 1.0 GiB (E) is the prompt executor / MoE arena / MTP side against vanilla's equivalents (vanilla borrows its prompt buffers from 2,089 cache slots, 3.98 GiB; ours borrows 2,238 slots for the
  prefill arena only and keeps the 818 MiB MoE arena and 264 MiB prompt stage resident). The per-site ledger is what splits this; it was not available before this branch.

Reserve: at decode ours has 563 MiB free (a verifier assembly of 514 out of the 1,077 left by the cache). Vanilla runs with 389 MiB at the start of a request and 315 after its window captures, and the
full 5 x 245k session never took ours below 563 (nvidia-smi at 10 s, all four ours arms). The #2065 warning (below 512 MiB the Windows driver can page) does not apply to the Linux server; the laptop profile
sets its own `DECODE_RESERVE_MIB` (1024) and keeps it.

## 3. What each commit does

* `bea07c3d` `LELEKA_VRAM_LEDGER=1`: every `Context::allocate` is recorded by call site (innermost workspace frames), freed on release, and printed as a delta at each opening stage and at the decode notes,
  with the bytes the driver is estimated to reserve. `DBG vram` lines now show the lowest free VRAM seen, and a "decode end before disassemble" note reads the card after the graph pools exist.
* `8c9748a3` `SlabAllocator`/`DeviceSlice` in `leleka-cuda-driver`; `DenseWeightCache` allocates its weights through it. Requests up to 16 MiB are placed first-fit in 64 MiB slabs, 512-byte aligned;
  larger keep their own allocation. `DeviceBuffer` gained a `borrowed` flag (an alias frees nothing and is not charged). Tests: placement (aligned, non-overlapping, in-slab, hole filling, direct limit), a
  model of the dense mix that must save the rounding, and a CUDA test that reads every view back (passes on the RTX 3080 laptop).
* `981c7aad` `ExpertTierConfig::decode_reserve_mib` 300 -> 130, `decode_headroom_mib()` states the arithmetic (700 + 130 - 514 = 316 >= 315) and a startup warning fires for operator values below it.
* `521bfc91` the alias: `OriginalNativeEmbed::table_alias()` (a borrowed `DeviceBuffer` over the mapped host copy, not charged), `OriginalPromptEmbedding::alias_native`, native head/embedding opened first. Off by default:
  the MTP drafter gathers one row per draft step over PCIe, in a graph that runs beside the expert staging traffic, and a latency of tens of microseconds per row could cost what 166 slots gain (E: the slot gap
  as a whole is 0.2-0.6 ms/token in the parity audit). It has its own A/B arm and identity arm.

## 4. Not done, and why (the next candidates, all need the ledger run first)

| candidate | size (E) | why not now |
| --- | ---: | --- |
| carve the prompt-only buffers (MoE arena stream-K workspace and prompt device buffers, `kv.prompt_stage` 264 MiB) from the lent slots as vanilla does | 0.5-0.9 GiB, +250..450 slots | needs the per-site sizes; every lent MiB is refilled after the prefill (307-419 ms per request for 4.2 GiB), so the TTFT cost must be measured |
| the 36 GDN mirrors (3 MiB each take 4), the QSA/GDN scratch and the MoE arena buffers through the slab | 40-120 MiB | same mechanism as the dense slab, sizes from the ledger |
| per-layer quota granularity: up to 93 MiB (average 47 MiB, 24 slots) of the cache is the remainder that does not make a full 48-slot step | 0-48 slots | the slot table indexes layers as `layer * quota`; uneven quotas change the table |
| a smaller prefill loan (ours 2,238 slots against vanilla's 2,089) | 0 VRAM, shorter refill | not a footprint item |

## 5. Not verified

* Everything about 5090 behaviour: no GPU run was possible (the queue belongs to the decode-tail DEV). The slab and alias were exercised only on the RTX 3080 laptop with unit/CUDA tests; the sealed sm_120 kernels cannot load there,
  so `native_embed_table_alias_*` (ignored) has to be run on the server.
* That the 5090 driver rounds like the laptop's: the token table (322.1 -> 324.0) and the sum 688/126/57 agree, the dense stage after this change will show it (the dense summary line and the ledger).
* The slot gain is arithmetic from the log (1.952 MiB per slot, 48-slot quota steps), not a measurement.
* That 316 MiB free at decode is safe for the whole 256k session (vanilla's floor is the only evidence). The A/B job samples the card every 100 ms and prints the lowest free value per arm.
* That the alias does not slow the drafter.

## 6. First A/B (7823672f): every request failed, why, and the fix

`runs/slots-footprint/slots-noseed-r2/r4` (both INVALID, turn 1 `status:failed` after 2 s): the cache opened with 11,664 slots (22,765 MiB) and the first 8192-token chunk died in layer 27 (QSA) with
`driver error: BudgetExceeded`. Not the card: 869 MiB were physically free. The **Context budget** (`E2E_GPU_BUDGET` / profile `gpu_budget_bytes`, 30 GiB = 30,720 MiB) is charged with the *requested* bytes
of every allocation, not the driver's rounding. Accounted before the cache: 7,626 + 24 (slab padding) = 7,650 MiB; plus 22,765 for the cache = 30,415, leaving 305 MiB of budget for everything allocated later
(the lazy QSA/prefill buffers of the first chunk, then the 514 MiB verifier). The base build had 1,080 MiB of budget slack (22,014 + 7,626 = 29,640) and the planner never looked at the budget: it sized from the
card (`memory_info().0`) alone, and for the base the two coincided to a MiB. The slab saved physical bytes the budget never counted, so the card-only planner grew the cache into the budget.

Fix (`usable_room` in `original_cache_startup.rs`): every sizing step (auto count, per-layer cap, profile cap, the shrink loop after the cache opens) uses `min(card free, budget - allocated)` and subtracts the
same reserve from that, so the reserve is kept under the budget exactly as on the card. Unit tests pin the arithmetic with the numbers of the failed run. The decode reserve default went back to 300.
The slab gain exists only if the budget is raised by about what it saved: with 30 GiB the budget-aware planner gives ~11,300 slots (no gain); with 31,300 MiB (the job's new default; the card has 31,603 MiB free at start,
the governor only notes `free < budget`) the card binds again and the cache is ~11,570 slots with the same 1,000 MiB reserve under both ceilings. The product profile `deploy/rust-runtime/profiles/rtx5090-32g.json`
carried 32,212,254,720 (30 GiB) and had to be raised for the gain to reach the product. **Deploy change on branch `claude/speed-train3` (one commit, owner confirmation required before merge):**
`gpu_budget_bytes` 32,212,254,720 -> 32,819,404,800 (31,299 MiB; the "31,300 MiB" of this page is that value, the one the smoke and the A/B job ran), also in `deploy/rust-runtime/leleka-inference.service`, with the deploy tests updated. Needed for the dense-slab slot gain to reach the
product; the smoke with this budget (about 11,568 slots) measured a lowest free VRAM of 1,035 MiB. Effects read from the deploy crate: preflight requires `min_vram_free_mib` (unset for this profile, so the budget)
free at start: 31,299 MiB instead of 30,720, against 32,110 MiB on an idle 5090 (nvidia-smi), i.e. 811 MiB of spare instead of 1,390 (a desktop session holding more than that now fails preflight; the workstation
preset still caps the budget at free minus 2 GiB). The prompt chunk rule `prefill_capacity_for_budget` sees 30 whole GiB and keeps 8192. A whole-GiB `--gpu-budget-gib` request cannot restate 31,299 MiB.
Revert: restore `gpu_budget_bytes` to 32212254720 (and the same number in the service file and the config test).
