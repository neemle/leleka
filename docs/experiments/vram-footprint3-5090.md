# 5090 expert slots, third pass: the opt-ins measured, the MTP dense roles shared, the placement gate (claude/slots-footprint3)

Date 2026-10-31. RTX 5090, frozen corpus, upstream ranked profile, product budget 31,299 MiB, server uptime ~16 h. Base = `main` 4a1b9bfec (the footprint2 merge). Labels: M measured in the run named, E estimate, U unverified.
Follows [vram-footprint2-5090](vram-footprint2-5090.md).

## 1. Result

| item | status | slots on the 5090 |
| --- | --- | ---: |
| `LELEKA_PROMPT_EMBED_ALIAS=1` (+144 slots measured, 324 MiB) | measured, **no gain**; stays OFF | 12,288 |
| decode reserve 300 -> 130 MiB (+48 slots measured, 170 MiB) | measured, **no gain**, lowest free VRAM 407 MiB; stays at 300 | 12,192 |
| both | +1.7 % tok/s, inside the noise; stays OFF (lowest free VRAM 355 MiB) | 12,384 |
| MTP dense roles shared with the RT bank (new, default ON, `LELEKA_FOOTPRINT_LEGACY=1` off) | byte-equality proven on the server at every start; 109.1 MiB released | 12,144 -> 12,192 |
| QSA prompt scratch (128 MiB) / GDN prompt device (50 MiB) carved from the lent slots | **not implemented** (section 4) | |
| placement gate of the larger cache (11,568 -> 12,192 slots) | **PASS** (section 3) | |

## 2. Paired A/B of the two opt-ins, `runs/footprint3-ab` (job `footprint3-ab`, 2026-10-31 08:07-09:17Z)

ONE binary (`dt/bin-footprint3a` = main 4a1b9bfec), arms by environment only, 5 turns to ~245k, seed OFF, auto slots, all 18 runs VALID (final turn 246,885 / 247,062 input tokens, turn-5 `window.ple` 0.16-0.19 ms). 9 pairs (pair k = runs 2k-1, 2k), the base arm ran 9 times,
the order inside a pair alternated.

| arm | runs | slots | lowest free VRAM | tok/s T1..T5 | all-turn | tokens/round T1..T5 | ms/round T1..T5 | mean ms/round |
| --- | ---: | ---: | ---: | --- | ---: | --- | --- | ---: |
| base (main defaults) | 9 | 12,144 | 499 MiB | 132.2 148.2 151.3 139.6 149.5 | 144.2 | 2.04 2.11 2.15 1.86 2.05 | 15.46 14.23 14.23 13.30 13.68 | 14.18 |
| alias | 3 | 12,288 | 543 MiB | 135.6 144.3 149.7 144.2 139.9 | 142.7 | 2.09 2.00 2.16 2.01 1.88 | 15.44 13.83 14.45 13.93 13.47 | 14.22 |
| reserve 130 | 3 | 12,192 | 407 MiB | 142.7 148.6 142.3 141.0 142.4 | 143.4 | 2.15 2.15 2.02 1.95 1.96 | 15.10 14.46 14.17 13.86 13.74 | 14.27 |
| both | 3 | 12,384 | 355 MiB | 135.9 145.2 159.0 145.5 145.5 | 146.2 | 2.12 2.04 2.20 1.92 1.96 | 15.58 14.01 13.80 13.19 13.46 | 14.01 |

Pairs (all-turn tok/s, candidate against the base run next to it):

| candidate | pair 1 | pair 2 | pair 3 | mean |
| --- | ---: | ---: | ---: | ---: |
| alias | -1.32 % | +0.89 % | -2.23 % | **-0.89 %** |
| reserve 130 | -1.20 % | +1.46 % | -2.87 % | **-0.87 %** |
| both | +1.71 % | -0.15 % | +3.52 % | **+1.69 %** |

Reading it:

* The nine base runs spread by 141-147 tok/s all-turn (SD about 1.3 %); five of them reproduce the same text (tokens/round 2.04 2.16 2.11 1.80 2.04), the other four differ. Every candidate result lies inside that spread. With three pairs nothing here is distinguishable from zero. M.
* The alias adds 144 slots (1.2 %); the reserve adds 48 (one quota step, 0.4 %) although it frees 170 MiB: the planner grows in whole 48-slot steps. At footprint2's measured rate (576 slots, -0.46 ms/round) the expected effect is -0.12 ms/round for the alias, -0.04 ms for the reserve (E): below what 3 pairs resolve. The per-window misses
  confirm it: CPU-pool entries per window in turns 3-5 are 29.9 (base), 30.4 (alias), 31.1 (reserve 130), 26.8 (both) (windows 20+ of each request, M).
* The alias also has a possible cost (the drafter gathers a row over PCIe): no sign of it in ms/round (14.22 against 14.18), but the sensitivity is that of the line above.
* **Decision (from this result only): no default changes.** Alias and reserve 130 stay opt-in. `both` is the only arm that moves (+1.7 %, ms/round 14.01 against 14.18, 10 % fewer CPU-pool entries) and also the one that gives up most headroom (355 MiB free at decode, vanilla runs at 315); three pairs with a
  per-pair range of -0.15..+3.52 % do not justify taking it. If it is wanted, it needs a longer series (10+ pairs) and the owner's word on the 130 MiB reserve. U.

## 3. Placement-class relative gate of the larger cache, `runs/footprint3-gate` (job `footprint3-gate`, 2026-10-31 09:19-09:32Z)

Teacher-forced replay of the 256k capture `night5-long-256k` (5 requests, 240 forced tokens each), static tier, seed OFF, upstream profile, RT directory set, `EXPERT_SLOTS=auto` with the card-bound budget (31 GiB), top-16 logprobs; one test binary (`dt/rt-footprint3b`, code 9e13fc809):

| process | setting | slots |
| --- | --- | ---: |
| ref | `LELEKA_FOOTPRINT_LEGACY=1` (main before footprint2, the previous 11,568) | 11,568 |
| new | defaults (footprint2 + MTP dense sharing; main alone has 12,144) | 12,192 |
| ph | CONTROL: legacy footprint with the placeholder profile (unranked placement; copy of `gpu-runs/baseline/profile.bin` frozen at `decode/assets/profile-placeholder.bin`, sha256 b3e62120...) | 11,568 |

| comparison against ref | common rows | different | argmax flips | d_top1 p99 | d_top1 max |
| --- | ---: | ---: | ---: | ---: | ---: |
| control (placeholder placement) | 1717 | 1684 | 43 (2.50 %) | 0.2313 | 0.7602 |
| larger cache (new) | 1821 | 1775 | 36 (1.98 %) | 0.1844 | 0.4739 |

Criterion of `decode/notes.md` (rows >= 1000 in both, p99 and max <= 1.5x the control, flips <= 2.8 %): the larger cache has p99 0.80x and max 0.62x of the control and 1.98 % flips: **PASS** (M). The ratio is against a control that itself shows 2.50 % flips, as in the earlier gates; this
is the placement class (GPU-resident experts round differently from the CPU's), one replay, one capture, no repeat of the control. Perplexity and agent-task completion were not measured (U).

## 4. Levers implemented and not implemented

* **MTP dense roles shared with the RT bank (done, 9e13fc809).** `OriginalServeStack::open` builds the MoE cache first (its `new` uploads the pinned pack's 26 dense roles, 109.1 MiB, read by the prompt path's draft-KV recording through `mtp_matrix`) and the RT bank next (its own copy).
  `MoeWeightCache::share_rt_mtp_dense` reads both device copies back, compares kind, shape, length and every byte, and only then adopts the RT bank's allocation and releases its own. On the server: `26 shared, 0 kept (0 differing), 109.1 MiB released`, free before the cache 24,717 -> 24,833 MiB, slots 12,144 -> 12,192
  (`runs/slots2/ledger-footprint3b`). Equality is proven at every start, not assumed from the common source; a role that differs (or is not in the RT bank) is left alone. Replay identity against `LELEKA_FOOTPRINT_LEGACY=1` at an equal fixed slot count: 353/353 rows bitwise identical, A/A floor 0
  (`runs/footprint3-id`, job `footprint3-id`). Unit test: the byte-equality predicate (`share_tests`).
* **QSA prompt scratch and GDN prompt device from the lent slots: not implemented, on purpose.** The ledger puts them at 128 MiB (`OriginalQsaPromptDevice::new_resident`: 64 MiB dequant scratch and a 64 MiB selection buffer) and 50 MiB (`OriginalGdnPromptDevice`: batch, scratch, two history buffers); they are prompt-only, but each is a `DeviceBuffer`
  the driver validates by identity (`own`, `validate`) in several places, so making them per-request means a lifecycle (allocate at the first chunk, release before the decode assembly, handle the no-prefill request) across those paths. The gain is +90 slots at most (E), 0.7 % of the cache and, at footprint2's rate, about 0.07 ms/round,
  which no series of this size can resolve. Not worth a risk to prefill correctness now.

## 5. What would raise the VRAM hit rate further (E, no run)

From the base runs of section 2 (turns 3-5, windows 20+): about 30 CPU-pool entries and 12.5 PCIe experts per window of 4 rows. A window routes 4 rows x 10 experts x 48 layers = 1,920 entries, so about 1.6 % are served by the CPU and under 0.7 % by PCIe: the VRAM hit rate is already about 97.7 %, vanilla's 97.6 %
(its figure includes 2 % skipped by the lossy tail skip; ours skips nothing). The remaining slot gap (12,575 - 12,192 = 383) is two thirds of footprint2's 576 slots, which bought -0.46 ms/round (section 5.1 of that page): about -0.3 ms/round if the rate holds (E). The ~3 ms window deficit is therefore not a hit-rate deficit: it is the cost
of serving ~30 entries on the CPU through 48 doorbells (about 0.1 ms per entry), where vanilla serves ~15. Levers that stay lossless: a smaller quota step (up to 48 slots, uneven quotas), the alias and reserve-130 slots when someone owns the headroom call, and the CPU-service path itself, not placement.
