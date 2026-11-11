# Why the VRAM expert hit share is lower than vanilla's: causes, sizes, cheapest next experiments (ledger C6, rows H1-H7), 2026-11-11

Branch `claude/prefill-latency`, HEAD `44059bdf0`. Read-only analysis of existing logs and code; no GPU job, no queue stub, no engine or host change, ledger untouched (suggested row text is in section 7).
Server data: `/data/leleka-e2e/` (read only). Labels: **M** measured in a log or A/B named here, **I** inferred (arithmetic or code reading), **U** unknown. Hit points are percentage points of routed entries served from VRAM.
Analysis scripts were run over ssh from stdin (`python3 -I -`), nothing was written on the server. The one script worth keeping (tier simulator) is in the appendix.

## 1. Result in ten lines

1. The shipped replay gap is **-1.5 to -1.6 points** (per-request mean A 90.21 / FP.1 90.03 against VANL 91.75 / 91.84; entry-weighted FP.1 92.23 against VANLP 93.71), not -2.0: the ledger's 90.8 is variant **B** (vanilla window), not the shipped A, and 92.8 is not reproduced by either weighting (section 2).
2. **Slots, 12,192 against 12,575 (-383): about 0.6 point (0.4-0.9)**, 0.35 ms/round. M slope: variant H (+192 slots) gave +0.44 (CI +0.19..+0.79); a static ranking on a real routing trace gives 0.0021 point per slot at 12.2k (I).
3. **Window width (T mix): about 0.5 point** (M: A against B on the same prompts, 3.55 against 2.90 tokens/round, hit 90.21 against 90.76). It is the price of the adaptive window that is kept, not a defect. In real sessions it is about half of the gap (-1.04 crm: 0.5; -0.69 ttt: 0.3).
4. **Layer allocation, a cause nobody listed: about 0.4 point (0.3-0.7), I.** The three 5090 profiles set `EXPERT_PER_LAYER=yes`, so the tier holds exactly 254 experts in every layer; vanilla fills the profile in global rank order (173..372 slots per layer). Swaps never cross layers, so the allocation is fixed for the life of the process. Layer 0 gets 254 against 372; static on a real trace: layer 0 hit 76.5 % against 95.6 %. This is the cause with the cheapest fix (existing switch `LELEKA_ORIGINAL_SERVE_EXPERT_PER_LAYER=no`, byte-neutral).
5. Slots and allocation together equal the structural gap of 1.0 point (B against VANL, M, one run each); T mix is the other 0.5. No room is left for a large unknown (<= 0.3).
6. Quota step of 48 slots: up to 47 slots lost (about 40 measured in MiB), <= 0.1 point; disappears with the global fill.
7. **Null or equal, checked:** tie order (X: -0.03, CI -0.42..+0.35), decay 0.85 (+0.26, n.s.), margin 1.0 (+0.05, n.s.), the policy code (literally equal, section 4), seed (off in both), profile (same sha `8f59b4aa8873209d`), the hit definition (entries on both sides), vanilla's async tier (never engaged).
8. **Remedies, not causes:** adapt every 2 (+0.70, CI +0.29..+1.26) and 192 swaps (+0.81, CI +0.46..+1.34) raise LEL's share; vanilla was never run with them, so they say nothing about the gap (they may help both).
9. Short requests: the gap is -3.1 on requests 1-3 of the replay (request 1, cold, -3.7), -1.0..-1.8 later. H7 is not a code difference; the first requests simply start from the weaker layout (points 2-4) with the fewest swap rounds to repair it. Per-window start-of-request series do not exist in any log.
10. Cheapest next: one routing dump of the Codex replay (existing switch) turns every remaining question into an offline simulation (section 6, E1); then `EXPERT_PER_LAYER=no` A/B (E2) and slots + alias (E3).

## 2. The numbers behind "-2.0 points"

Replay = first 30 requests of `nestng-crm-r2` (recorded VANL prompts); outputs diverge after the first differing token, so requests are not paired in content. Method as in `scripts/e2e/codex/speed/ab_report.py` (per-request mean of `tier_vram_pct`, requests with ptok > 200).

| run (path under `spd-gap/runs/main/` unless noted) | requests | hit, per-request mean | hit, decode-time weighted | tokens/round | ms/round |
| --- | ---: | ---: | ---: | ---: | ---: |
| A (shipped adaptive window) | 30 | 90.21 | 91.84 | 3.55 | 19.33 |
| B (vanilla window: fixed 4, floor 0.5) | 30 | 90.76 | 92.67 | 2.90 | 16.24 |
| FP.1 (`prefill-latency/runs/host-tier-experts-per-layer-profile`, shipped, profile on) | 30 | 90.03 (entry-weighted **92.23**) | | 3.39 (T per round 4.09) | |
| VANLP (vanilla 0.2.6, tail skip and CPU prefill share off) | 30 | 91.75 (entry-weighted **93.71**) | 93.59 | 2.95 (avg T 3.59) | 14.17 |
| VANL-noprof | 30 | 91.84 (entry-weighted 93.56) | 93.40 | 2.97 | 14.28 |

* Shipped gap: 1.5-1.6 (mean), 1.5 (entry-weighted), 1.6-1.8 (time-weighted). The ledger's "90.8 against 92.8, 28 % more misses" compares B with a vanilla figure I cannot reproduce (my VANL values are 91.75 / 93.71). Entry-weighted misses: 7.77 % against 6.29 % = +23.5 %.
* Real sessions (`codex-compare/runs/main/{LEL,VANL}`, three repetitions, decode-time weighted, reproduced with `session_hit.py` logic): nestng-crm 91.38 against 92.41 (-1.04), ttt 92.68 against 93.38 (-0.69). Time-weighted tokens/round: crm 3.71 against 3.10, ttt 3.14 against 2.81.
* Price of a point: at most 0.57 ms/round (lever 7: +3.5 points for -2.0 ms, `codex-compare-speed-gap.md` section "Real-session weighting"); the paired H arm gave -0.44 ms/round for +0.44 point (CI of ms/round -0.83..-3.55 %), i.e. up to about 1.0 per point with a wide interval. I convert at 0.57.

### 2.1 Where the gap sits in the replay, request by request (M)

60 shipped blocks (all `A.*` blocks of `ab-l1, ab-l3, ab-l3v2, ab-l5v2, ab-l6, ab-w, memory-tier-tie-spread-ab`, 30 requests each, per-request sd across blocks 0.2-0.8 except the diverging requests 7, 12, 15, 22, 23, 26) against the mean of the two VANL runs:

| requests | mean gap (LEL - VANL) |
| --- | ---: |
| 1-3 (1: 82.66 against 86.40, cold start from the profile; 2: 88.09 against 92.42) | **-3.08** |
| 4-10 | -0.97 |
| 11-20 | -1.44 |
| 21-30 | -1.75 |
| 4-30 | -1.43 |

Requests 12, 15, 22, 26 (gaps -5.7, -3.4, -5.3, -3.7) are the ones whose reply length differs most between the engines (for example request 12: 495 against 2,638 output tokens), so they say nothing about the tier alone.

By rounds in the real Codex cells (`engine-slice.log`, mean of per-request hit, crm): < 50 rounds -1.6, 50-100 -1.25, 100-200 -3.0, 200-400 -1.1, 400-800 -0.1, 800-1600 -1.6, > 1600 +0.5 (n = 5-45 per bin). Short requests carry the larger gap but only 10-12 % of the decode time.

## 3. Ranked causes

Hit-point sizes are for the shipped replay (-1.5 to -1.6) unless stated. ms/round = points x 0.57 (cap).

| # | cause | size, hit points | ms/round | status of the number | placement-class gate (all of these: a cache never changes the answer in principle, but a GPU expert rounds differently from the CPU one, so every change of what is resident is placement-class) |
| --- | --- | --- | --- | --- | --- |
| 1 | **Slots 12,192 against 12,575 (-383, -3.0 %)** (H4) | **0.6** (0.4-0.9) | 0.35 (0.2-0.5) | M slope: H arm (12,384 slots, +192, log `ab-l3v2/H.1/engine.log`) +0.44 point, CI +0.19..+0.79, so 0.0023 per slot, x383 = 0.88. M on a real routing trace (static top-N of the shipped ranking, section 5): 11,280 to 12,192 = +1.91 for 912 slots = 0.0021 per slot; 12,192 to 12,575 = +0.63. Footprint rate of `vram-footprint3-5090.md` (576 slots = -0.46 ms): 0.3 ms for 383. The extrapolation to +383 is I | placement-class: `q_tail_gate` against the control placement (`vram-footprint3-5090.md` section 3: 11,568 to 12,192 PASS), VRAM floor (vanilla runs down to 315 MiB free; the "both" opt-ins reached 355 MiB), zero OOM in the 256k run |
| 2 | **Window width (T mix)** (candidate 4) | **0.5** (0.3-0.55 replay; 0.5 crm, 0.3 ttt real) | 0.3 (already inside the +3.1 ms price of the adaptive window) | M: same prompts, only the window differs, A 90.21 / 3.55 tok/round against B 90.76 / 2.90 (n = 1 run each, block sd 0.23, so +-0.3). Slope -0.85 per token/round x LEL-VANL difference 0.44 (replay), 0.61 (crm), 0.33 (ttt). Cross-block slope of the 60 A blocks -0.46 +- 0.35. Lever 6 pair D against A: tokens/round +0.10, hit -0.05. The cross-request gradient is far steeper (VANL -3.4, LEL -1.1..-1.9 per token/round; hit 94-95 % at < 2.6 tokens/round, 89 % at > 3.8) but most of that is content, not window: matching requests on tokens/round shrinks the real-session gap to -0.7 (crm), +0.3 (ttt), -0.2 (both), which over-corrects because LEL's higher tokens/round is partly its own window | the window policy itself is exact speculation (bitwise per accepted token for a fixed placement); changing it moves the placement, so a default change needs the placement gate. Not proposed: lever 6 showed no net gain from narrowing |
| 3 | **Uniform layer quota against global rank fill** (new) | **0.4** (0.3-0.7) | 0.2 (0.17-0.4) | I: static at equal N = 12,192 on the real trace 89.99 (254 per layer) against 90.71 (global), +0.72; adaptive simulation +0.29 (section 5; that trace has far fewer swaps wanted than the cap, so it understates a cap-bound Codex session). Per layer: layer 0 76.5 -> 95.6, layer 1 88.2 -> 94.6, layer 2 86.0 -> 94.1. Shape matches the FP.1 per-layer counters (layers 0-2 worst; ledger V5/V7: layer 0 has 6.91 non-resident distinct experts per window, 5.4 in layers 1-2, 1.94 in layers 32-47). M for the cold start: request 1 gap -3.7 | same gate as 1; byte-neutral (no VRAM change) |
| 4 | Quota step of 48 slots | <= 0.1 | <= 0.05 | I: `size_per_layer` takes `quota = cap / sum(layer blobs)` (`open_parts.rs:56-58`), so up to 47 slots stay empty; `vram-footprint-5090.md` section 2 measured 77 MiB of quota rounding (about 40 slots) | disappears with cause 3 (global fill is byte-accurate); same gate |
| 5 | Adaptation speed and cap (H6, H7) | **0 as a cause**; remedy 0.7 (every 2) and 0.8 (192 swaps) | W1 decode +1.59 % (CI +0.86..+2.32) with ms/round flat | M (`spd-gap/runs/ab-w`, 5 pairs): W1 +0.70 (+0.29..+1.26), W2 +0.81 (+0.46..+1.34), W3 +0.26 (-0.61..+1.18), W4 +0.05 (-0.43..+0.55). Policy and cadence are literally equal to vanilla's (section 4); both engines run at the cap in short requests (swaps per adaptation, requests under 100 rounds: LEL 90.6, VANL 87.7; overall LEL 58.9 against VANL 52.6, +12 %, which follows the +14 % window rows). Vanilla with these knobs: **U** | swap schedule is placement-class; the adaptive tier is not reproducible run to run (A/A `out_sha` floor 10 of 30), so the gate is statistical |
| 6 | Tie order of equal-gain swaps (H5) | **0** | 0 | M (`memory-tier-tie-spread-ab`, X against A, 5 pairs): -0.03 (CI -0.42..+0.35), decode +0.10 %. The offline simulator gives 96.17 against 96.17 | not needed |
| 7 | Usage rows vanilla counts and LEL does not | U, <= 0.1 | | I: vanilla reads parts of <= 64 tokens (`--short-read`, `generate.cpp:775`, `windows_ok` 13216) through verify windows, which add to `usage` (`expert_source.cpp:4824-4826`), plus a T = 1 first window per request (`generate.cpp:15033`). LEL reads the prompt batched. 19 % of LEL requests have < 64 uncached tokens (`codex-compare-speed-gap.md` section 1). Not tested | needs code; placement-class |

## 4. What was compared literally and found equal (candidates 2-5 of the question)

| item | vanilla (`engine/strata/src`) | LEL | verdict |
| --- | --- | --- | --- |
| profile | `--expert-profile` `/home/para/work/vanilla-strata/control/data/expert-profile.bin`, "24576 ranked pairs" (`VANLP/engine.log:9`) | `ours-assets/data/expert-profile.bin`, pinned sha preflight (`A/up-foreground.txt`) | both sha256 `8f59b4aa8873209d...` (checked on the server) |
| initial fill | global: first N ranked pairs, "PROFILE, ranked by routing frequency, no eviction" (`generate.cpp:6535-6560`; per-layer is the opt-in `--expert-cache-per-layer`, `generate.cpp:577, 6333`) | **per layer**: `fill_ranked` takes each layer's first `quota` pairs and skips the rest of a full layer (`open_tier.rs:98-121`); sizes `quota` x 48 (`original_cache_startup.rs:96-102`, `open_parts.rs:101-102`); `EXPERT_PER_LAYER=yes` in all three 5090 profiles (`deploy/rust-runtime/profiles/rtx5090-32g*.json` line 16/17) | **differs** (cause 3). Log: LEL "12192 slots (23.24 GiB, per layer)", vanilla "12575 slots, 23.87 GiB" |
| slot count | auto: free 24.77 GiB - 700 MiB - 218 MiB (draft head) = 23.87 GiB (`VANLP/engine.log:24-25`) | `initial_slots` and `size_per_layer`: (room - reserve 700 - decode reserve 300 ...) in 48-slot steps (`open_parts.rs:24-65`, defaults `tail_skip_rank.rs:76-83`) | differs by 383 (cause 1); account in `vram-footprint-5090.md` section 2 and `vram-footprint3-5090.md` section 1 (decode reserve 300 -> 130 = +48 measured, alias +144 measured, quota step, dense rounding) |
| seed from the prompt | none (the "prompt's seed" exists only in `STRATA_RAM_ADAPT2`, `generate.cpp:15116`) | engine default on, **off in the 5090 profiles** (`LELEKA_ORIGINAL_SERVE_SEED=off`, `tail_skip_rank.rs:202-214`) | equal in the compared runs |
| lent slots | last k slots lent, `p.lent` remembers (layer, expert) and `refill` restores the same experts (`generate.cpp:13477-13530, 13450-13475`); `apply_pending(true)` first (`14068`) | `loan_slots`, `refill_lent` through `needs_refill(slot)` = the slot's own expert (`open_tier.rs:188-231`); `begin_prefill` waits for swaps (`original_serve_stack_prefill_phase.rs:51-58`); `needs_refill` returns the slot's recorded owner (`original_expert_cache_verify_and_lend.rs:112-115`) | equal; usage and decay are not touched by the prefill (no seed) |
| what is counted into `usage` | every entry of every window row, hit or not, rejected draft rows included (`expert_source.cpp:4824-4826`) | `note_usage`: every id of the group's rows (`source_spans.rs:147-156`) | equal (per entry, not per distinct expert) |
| candidates and victims | cand: non-resident with `u >= 2.0`, sorted descending; victims: resident, `partial_sort` ascending; pair while `cand >= vict + 1.5`; sort by gain, cap 96 (`generate.cpp:10443-10458`) | `partition_layer` (`>= min_count`), `trim_victims`, `push_pairs` (`c < v + margin` breaks), truncate (`split_group_pcie.rs:247-314`) | equal; only the order of exact ties is unspecified in vanilla (`std::sort`) and "ascending expert, low layer first" in LEL (`swap_tie_order.rs:22-26`); measured null (cause 6) |
| decay | `usage *= 0.7` at the end of every adapt() that ran; no decay when the previous swaps are still in flight (`generate.cpp:10433, 10590`) | `begin_adaptation`: pending swaps return before the decay; then `usage *= decay` (`source_spans.rs:109-131`) | equal |
| cadence | `((rounds + 1) % adapt_every) == 0`, `rounds` is process-global (declared outside the request loop, `generate.cpp:11311, 15269`); the warm-up interval exists only for sm_86 opt-in (`nv_defaults.cpp:73-92`, `generate.cpp:3267-3277`), so none on the 5090 | `next_round % 4 == 0`, global counter (FP.1: 843 adaptations in the 3,375-round request = floor(3467/4) - floor(92/4)) | equal modulo the T = 1 first window vanilla counts as a round (LEL's handling of the first token: not verified) |
| landing of the swaps | `apply_pending(true)` at every window start while swaps are pending (`generate.cpp:15099`; `STRATA_ADAPT_NOWAIT` only in the sm_86/sm_60 defaults) | `apply_pending` waits (`swap_wait`, `source_spans.rs:100-107`) | equal; the wait costs 0.2-0.75 ms/window in vanilla (timing lines, 4 % of a window in the busy requests) and 0.58 ms/round in LEL (`round.apply_pending`) |
| async tier | measured per session, "tried once the session shows the swaps hold the windows up" (`VANLP/engine.log:42`); no "asynchronous adaptive tier" line anywhere in the run, i.e. blocking throughout (the tier's wait is 1.4-4.6 % of a window in the timing lines, below the 5 % trigger of `adapt_async_default.hpp`) | blocking | equal |
| hit definition | `req_hits / (lookups + offload)` = VRAM entries over all routed entries; PCIe counts as a miss; tail skip off in VANL (`generate.cpp:15531-15533, 15681-15691`) | `vram / (vram + pcie + cpu)` entries, tail skip off | equal. Window rows: vanilla counts from the first T = 1 window (`decode_hits0` is taken before it, `14359`), LEL from the first verify window |

## 5. Offline evidence from an existing routing trace (no new run)

Input: `/data/leleka-e2e/runs/single-copy-ab/route-sparse/routing.bin` (sha256 `410f7f649e17b3dc...`, 735 decode windows, mean 2.68 rows, 5 turns of 300 tokens each of a 46k-247k code-reading session, `LELEKA_ORIGINAL_SERVE_DUMP_ROUTING`), profile `8f59b4aa...`. The simulator in the appendix reproduces the numbers `routing-lead.txt` of that run published for the static tier (90.7 at 12,192, 88.8 at 11,280), so the loader and the ranking are right.

| placement | static (no adaptation) | adaptive (every 4, 96 swaps, decay 0.7, margin 1.5; ideal landing) |
| --- | ---: | ---: |
| LEL: 254 per layer, 12,192 | 89.99 | 96.17 |
| global rank, 12,192 (allocation only) | 90.71 (+0.72) | 96.46 (+0.29) |
| uniform 262 per layer, 12,576 (slots only) | 90.75 (+0.76) | 96.51 (+0.34) |
| VANL: global rank, 12,575 | 91.34 (+1.35) | 96.75 (+0.58) |

Caveats that matter: (a) this trace is coherent code reading and asks for only 32 swaps per adaptation (the cap is 96, the Codex replay uses 85-96 in short requests), so the adaptive rows understate what a cap-bound session loses; the static rows have no such dependence. (b) the simulator does not reproduce the measured knob effects (W1 sim -0.11 against M +0.70, W2 0.00 against +0.81), for the same reason; it must not be used for the knobs until it runs on a Codex-replay dump (E1). (c) one trace, one session. The static rows agree with the independent A/B slope (cause 1), which is why I use them for sizes 1 and 3.

Per-layer slots of the global fill (first 12,192 ranked pairs): 363, 313, 307, 183, 244, 257, 287, 288, 251, 252, 276, 266, 268, 288, 252, 168, 197, 254, 291, 250, 253, 277, 291, 231, 259, 254, 283, 265, 279, 299, 277, 207, 224, 259, 285, 252, 253, 247, 290, 207, 219, 231, 234, 188, 216, 220, 225, 212 (680 slots sit in a different layer than under the uniform quota). At 12,575: 372, 331, 314, 185, ... 173 (layer 15) ... 224 (layer 47). Layer groups 0-15 / 16-31 / 32-47: 4,365 / 4,270 / 3,940 against 4,064 each.

## 6. Cheapest next experiments (describe only; no stub written)

Order by cost per answered question. `SPD` = `scripts/e2e/codex/speed/spd_ab_job.sh`; every new environment variable has to be added to its `unset` list (line 72) as well, or the next block inherits it (the ab-l5 and ab-l3h contamination, `codex-compare-speed-gap.md`).

| id | experiment | switch / code | variant to queue | expected size | evidence used |
| --- | --- | --- | --- | --- | --- |
| E1 | **Routing dump of the Codex replay**, shipped config and B, plus vanilla with `--dump-routing` on the same prompts; then everything below as an offline simulation | `LELEKA_ORIGINAL_SERVE_DUMP_ROUTING=<run>/routing.bin` exists (`settings/memory.rs:84`, records written by `record_routing`, `span_cache_and_pcie_lag.rs:202`); vanilla flag `--dump-routing` (`generate.cpp:2487`). New: one variant line in `SPD` (env only, not a perf arm), vanilla needs an extra-argument hook in `spd_van_job2.sh` | one block each of A, B and VANL, 30 requests, about 6 min each, about 300 MB each (3.3 M records) | answers allocation, slots, knobs, tie order and the first-rounds profile (hit by window index, request boundaries from the engine log's rounds) to about +-0.2 point; the simulator must first reproduce A's 90.2 / 92.2 and VANL's 91.75 / 93.7, else its knob results stay unused | section 5 (static agreement with M); the knob mismatch of caveat (b) |
| E2 | **Global fill A/B** (cause 3 + 4) | `LELEKA_ORIGINAL_SERVE_EXPERT_PER_LAYER=no` (code path `open_parts.rs:104-106`, ran once in `ours-decode-5090.md` o-global, 11,320 slots, old build, n = 1, no visible difference there: weak) | `memory-tier-global-fill-ab`, A against variant PG, 10 pairs; read the log line first (expect about 12,2xx slots at the same 23.24 GiB, "global" instead of "per layer") | VRAM share +0.3..+0.7, ms/round -0.2..-0.4; decode +0.5..+1 % (E) | cause 3, section 5 |
| E3 | **Slots to vanilla's count** (cause 1) | existing: `DECODE_RESERVE_MIB=130`, `VRAM_RESERVE_MIB=500` (H, 12,384 slots measured) + `LELEKA_PROMPT_EMBED_ALIAS=1` (+144 measured, `vram-footprint3-5090.md`) = about 12,528, 47 below vanilla | `memory-tier-slots-alias-ab`, A against H2, 10 pairs, once at 256k for the lowest free VRAM | VRAM share +0.8..+1.0 against A (H +0.44 plus alias about +0.33), ms/round -0.5..-0.9 | ab-l3v2, cause 1; risk: free VRAM below vanilla's 315 MiB floor (the "both" arm reached 355 MiB without the 500 MiB reserve), needs the owner's headroom call |
| E4 | **Cross-layer potential on real usage** (bounds cause 3 from Codex data, not the code-reading trace) | profile-only counters `tier.cross.within_gain / global_gain / n_within / n_global / miss_mass / usage_mass` exist at `44059bdf0` (`cross_layer_potential.rs`), no behaviour change | `host-tier-cross-layer-profile`: FP-like profile run of a HEAD build, 30 requests | the ratio (global_gain - within_gain) / within_gain per adaptation is the fraction of swap value that fixed quotas forbid; a direct size for cause 3 | cause 3 |
| E5 | **Window width, direct** (cause 2) | existing: fixed window 4 and floor 0.5 (variant B of the first spd runs; `FA` without the frozen tier), needs a variant line in `SPD` | `memory-tier-window-width-ab`, A against B, 5-10 pairs, read hit and tokens/round only | hit +0.5 for B at -0.65 tokens/round (the single pair above) | A against B |
| E6 | **Do the knobs help vanilla too** (remedy 5) | vanilla flags `--adapt-every 2`, `--adapt-swaps 192` (`generate.cpp:2664, 2778`); `spd_van_job2.sh` has no extra-argument hook (needs script) | `memory-tier-vanilla-knobs-ab`, VANL against VANL + each flag, 5 pairs, hit only | if vanilla gains +0.7/+0.8 as well, W1/W2 are generic and say nothing about the gap; if not, LEL has an adaptation deficit of that size and the swap-landing path is next | ab-w |
| E7 | W1 + W2 together on LEL, 10 pairs | env `LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=2` + `LELEKA_ORIGINAL_SERVE_ADAPT_SWAPS=192` | `memory-tier-adapt-every2-swaps192-ab` | hit +1.0..+1.5 (sum 1.5 less overlap), decode +1..+1.5 % (E); a remedy, placement-class | ab-w |

Not worth a run: tie order (null), decay and margin (null within CI), `spd-l3` G-style budget changes (the card binds, not the budget). A cold-start probe of request 1 is a by-product of E1 (the dump starts at process start).

## 7. Suggested row text for the ledger (orchestrator merges)

* H1: replay hit share shipped A 90.21 (mean per request) / FP.1 entry-weighted 92.23 against VANLP 91.75 / 93.71: gap -1.5 (not -2.0; 90.8 is variant B). Real sessions unchanged (-1.04, -0.69).
* H2: unchanged. Split of the real-session gap (I): T mix about 0.5 (crm) and 0.3 (ttt), layout (slots + allocation) the rest.
* H3: gap by request ordinal: 1-3 -3.1, 4-10 -1.0, 11-20 -1.4, 21-30 -1.75 (60 shipped blocks against two VANL runs); cold request 1 -3.7.
* H4: 12,192 = 254 x 48 (uniform quota); +192 slots (H, 12,384) = +0.44 point (CI +0.19..+0.79); estimate for +383: 0.6 (0.4-0.9); new sub-cause: uniform per-layer quota against vanilla's global rank fill, 0.4 (0.3-0.7, I), switch `EXPERT_PER_LAYER=no`, A/B not run.
* H5: `memory-tier-tie-spread-ab` first half done (A/X, 5 pairs): VRAM share -0.03 (CI -0.42..+0.35), decode +0.10 %: no effect. Status: closed unless the second half changes it.
* H6: `ab-w` done (5 pairs each): every 2 +0.70, 192 swaps +0.81, decay 0.85 +0.26 (n.s.), margin 1.0 +0.05 (n.s.). These are remedies; vanilla with the same knobs not measured.
* H7: not a code difference (policy, cadence, decay, lent-slot refill literally equal, section 4 of this note); the first requests start from the weaker layout; per-window series missing, answered by E1.

## Appendix: tier simulator (offline, stdlib only; section 5 numbers)

Run: `python3 -I - ROUTING.bin PROFILE.bin < tier_sim.py` on the server (read-only). Vanilla's `std::sort` tie order is not reproducible; ties use ascending expert, as `choose_swaps_by` does. Swaps land before the next window.

```python
import struct, sys
L, E, K = 48, 512, 10
raw = open(sys.argv[1], 'rb').read(); rec = 8 + 8 * K
wins, cur, last = [], None, -1
for o in range(0, len(raw) - rec + 1, rec):                      # a window starts when the layer number drops
    layer = struct.unpack_from('<i', raw, o)[0]
    if cur is None or layer < last:
        cur = [[] for _ in range(L)]; wins.append(cur)
    cur[layer].extend(struct.unpack_from('<%di' % K, raw, o + 8)); last = layer
f = open(sys.argv[2], 'rb').read()
pairs = [struct.unpack_from('<HH', f, 24 + 4 * i) for i in range(struct.unpack_from('<I', f, 20)[0])]

def initial(mode, n):                      # 'global': first n ranked pairs (vanilla); 'uniform': first n/48 pairs of each layer (LEL)
    res, taken = [set() for _ in range(L)], [0] * L
    for l, e in (pairs[:n] if mode == 'global' else pairs):
        if mode == 'global' or taken[l] < n // L:
            res[l].add(e); taken[l] += 1
    return res

def choose(usage, res, cap, margin, min_count, tie):   # generate.cpp adapt() / choose_swaps_by
    swaps = []
    for l in range(L):
        u = usage[l]
        cand = sorted(((u[e], e) for e in range(E) if e not in res[l] and u[e] >= min_count), key=lambda t: (-t[0], t[1]))
        vict = sorted(((u[e], e) for e in res[l]), key=lambda t: (t[0], t[1]))
        for rank, (c, v) in enumerate(zip(cand, vict)):
            if c[0] < v[0] + margin: break
            swaps.append((c[0] - v[0], l, c[1], v[1], rank))
    swaps.sort(key=(lambda s: -s[0]) if tie == 'low' else (lambda s: (-s[0], s[4], s[1])))
    return swaps[:cap]

def run(res, adapt=True, every=4, cap=96, decay=0.7, margin=1.5, min_count=2.0, tie='low'):
    usage, hit, tot = [[0.0] * E for _ in range(L)], 0, 0
    for w, win in enumerate(wins):
        for l in range(L):
            for e in win[l]:
                usage[l][e] += 1.0; tot += 1; hit += e in res[l]     # every entry of every row counts, hit or not
        if adapt and (w + 1) % every == 0:
            for _, l, i, o, _ in choose(usage, res, cap, margin, min_count, tie):
                res[l].discard(o); res[l].add(i)
            usage = [[v * decay for v in u] for u in usage]
    return 100.0 * hit / tot

for name, mode, n in (('LEL 12192 uniform', 'uniform', 12192), ('global 12192', 'global', 12192),
                      ('uniform 12576', 'uniform', 12576), ('VANL 12575 global', 'global', 12575)):
    print('%-20s static %.2f   adaptive %.2f' % (name, run(initial(mode, n), adapt=False), run(initial(mode, n))))
```

Output on the trace above: `LEL 12192 uniform static 89.99 adaptive 96.17`, `global 12192 90.71 / 96.46`, `uniform 12576 90.75 / 96.51`, `VANL 12575 global 91.34 / 96.75`.
