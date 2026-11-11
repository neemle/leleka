# FFN phase of the verify graph: where the loss of ledger row V2 is, and what the device can do about it

Status: analysis and design, 2026-11-11, branch `claude/v2-ffn-design`. No code of the engine changed, no GPU used, nothing measured on a GPU for this document: every number comes from the existing CUPTI windows of request 29 (read-only on `rnr5090`) through `scripts/e2e/codex/speed/ffn_phase_timeline.py`. Estimates for code that does not exist yet are marked as estimates.

## 0. Answer first

**The remaining ~1 ms of V2 is not in the device part.** Once the shared expert is on its own stream (`SIDE_SHARED`, ledger V4a, ON in the three 5090 profiles), the device chain of the FFN phase is at parity with vanilla Strata 0.2.6 (VANL), and what is left is the time the CPU rows (and the PCIe copies) of the expert tier arrive after the doorbell. That is the host/tier question of V5/V7 (owner `hex-finish`).

The numbers (ms per verify graph, LEL minus VANL, same window rows T, same layer kinds, per layer class; `ffn_phase_timeline.py loss`, windows `CY.1` = profile set against `VANL`; 1 se is the standard error over graphs):

| | T=2 | T=3 | T=4 | CY.1's own T mix (T2 54 %, T3 39 %, T4 7 %) |
| --- | ---: | ---: | ---: | ---: |
| FFN phase LEL (CY.1) / VANL | 4.400 / 3.787 | 5.677 / 4.634 | 8.945 / 5.984 | 5.220 / 4.272 |
| difference (1 se) | +0.613 (0.217) | +1.043 (0.224) | +2.960 (0.564) | **+0.948** |
| per-graph median difference | +0.663 | +0.833 | +1.061 | |
| device chain of layers with no PCIe leg and no CPU wait (class F) | -0.036 | +0.008 | +0.091 | **-0.010** |
| arrival of the CPU rows / PCIe leg in the waiting layers (class C and X, wait M end) | +0.756 | +0.993 | +2.028 | **+0.939** |
| tail after the arrival (copy rows, add_hits) in those layers | -0.083 | -0.124 | -0.177 | **-0.106** |
| class mix (more waiting layers in LEL: expert-tier state) | -0.024 | +0.167 | +1.019 | +0.125 |

(The rows add up to the difference.) The control windows give the same picture before `SIDE_SHARED`: `CL.1` (the window the V2 cell 6.600 comes from; own mix T2 24 %, T3 62 %, T4 13 %) is +1.080 = F +0.374, arrival +0.790, tail -0.127, mix +0.042; `CE.1` (`CL.1` + `SIDE_SHARED`) F +0.009, i.e. V4a took +0.365 out of the device chain (the ledger cell says -0.333), and the arrival term stays at +0.947. So the arrival term is +0.79 .. +1.11 ms in every LEL window (CL.1, CL.2, CE.1, CT.1, CY.1), whatever the device switches; the device term is +0.32 .. +0.37 without `SIDE_SHARED` and -0.01 .. +0.03 with it.

What the device does in the meantime: in CY.1 the device waits for the host (wait M beyond its 1.5 us floor, plus wait B beyond 2.3 us) 1.72 / 2.41 / 5.05 ms per graph at T=2/3/4 (39 / 42 / 56 % of the FFN phase); in VANL 0.51 / 0.59 / 0.82 ms (13 / 13 / 14 %; its PCIe time is kernel time, `fetch_blobs`, 0.48 / 0.71 / 1.32 ms, not idle). The difference in M wait idle (+0.89 / +1.13 / +2.03 ms) is the gap.

What the device can still do: three small, bitwise-testable changes that make the F layers (and the tail of all layers) faster than VANL's, **0.20 .. 0.23 ms per graph in total as an upper range (4.2 .. 4.8 us per layer, estimate, section 4)**. That is 32 % / 22 % / 8 % of the T-matched gap at T=2 / 3 / 4 and does not close V2; it is worth doing because it is cheap and independent of the host, but V2 closes only with the arrival time. Section 5 lists what belongs to the other owner, with the evidence collected here.

## 1. Data and method

| variant | what it is | session | graphs of 48 doorbells | window file |
| --- | --- | --- | ---: | --- |
| `CL.2` | LEL control, lever 1 (`ATTN_DAILY`, `GU_SWIGLU`), no side streams, `bin-verify-switches` | verify-new-switches-cupti-windows | 833 | `/data/leleka-e2e/spd-gap/runs/verify-new-switches-cupti-windows/CL.2/win-r29.lct` |
| `CY.1` | LEL profile set: side streams (mixer, QSA, shared expert) + QSA prelude + the other new switches, same binary | same | 894 | `.../verify-new-switches-cupti-windows/CY.1/win-r29.lct` |
| `CL.1` | LEL control of the 2026-11-09 window (the V2 cell) | cupti | 771 | `/data/leleka-e2e/spd-gap/runs/cupti/CL.1/win-r29.lct` |
| `CE.1` | `CL.1` + `SIDE_SHARED` | cupti | 577 | `.../cupti/CE.1/win-r29.lct` |
| `CT.1` | `CL.1` + mixer, QSA and shared side branches | cupti | 565 | `.../cupti/CT.1/win-r29.lct` |
| `VANL` | vanilla 0.2.6, tail skip and CPU prefill share off | cupti | 893 | `.../cupti/VANL/win-r29.lct` (not under `codex-compare/runs`) |

Each is a 15 s window over request 29 of the `nestng-crm-r2` replay (67 k context). Extraction: `python3 -B ffn_phase_timeline.py extract TRACE LEL|VANL OUT.json.gz` (reads `lct.py` from `/data/leleka-e2e/decode/tools`, writes only to stdout/a file you name; I ran it with `nice -n 19` and pipe the script over ssh, so nothing was written on the server). A layer record is the kernels from its doorbell to its combine; reproduction of the ledger: the mean FFN phase (doorbell to `add_hits` end) x 48 is 6.597 ms for `CL.1` (ledger 6.600), 6.264 for `CE.1` (6.267), 5.281 for `VANL` (5.293).

Roles of the routed chain, in graph order: `DB` doorbell, `EQ` expert-input quantize, `WA` wait A (plan; plus `PC` plan copy in VANL, fused into `chain_wait_copy_i32` in LEL), `V_GU`/`V_DN` VRAM-tier gate/up(+SwiGLU+q8_1) and down, `WB` wait B (PCIe copies landed), `FB` VANL's `fetch_blobs`+`rebase_ptrs`, `P_GU`/`P_DN` the PCIe-tier pass (LEL launches it with the full `cap` grid every layer), `WM` wait M (CPU rows), `CR` copy rows, `AH` `add_hits`, `CB` combine; `SH` is the shared-expert chain. The phase ends at `AH`.

**Layer classes.** The expert tier decides how long a layer waits for the host, and the sessions differ in tier state, so layers are compared inside classes: **F** no PCIe leg and no CPU wait (wait M <= 4 us): the phase is the device chain; **C** CPU rows late (wait M > 4 us), no PCIe leg: phase = arrival of the CPU rows + tail; **X** a PCIe leg (LEL: wait B > 3.5 us; VANL: `fetch_blobs` > 2 us), with or without a CPU wait. The decomposition is a shift-share per (kind, T): Delta = sum over classes of w_VANL x (L - V) ["within"] + sum of (w_LEL - w_VANL) x L ["mix"], 36 GDN + 12 QSA layers per graph. Within C and X the difference is split into the end of wait M ("arrival") and the rest ("tail").

**What is NOT comparable, and why**
- Across sessions the expert-tier state differs (share of layers that are not class F, GDN T=3: CY.1 48 %, VANL 36 %; per layer group 36-72 % against 22-57 %). That is why the F-class device terms are compared and the class shares are kept as a separate "mix" term; the absolute FFN phase of two LEL variants (`CE.1` 6.264, `CT.1` 7.279, `CL.2` 6.195) is not a section delta of anything.
- The window row count T: VANL runs T=4 in 64 % of its graphs, LEL T=2/3 (CY.1 T=2 42 %, T=3 31 %); the ledger's V2 cells compare these two mixes. All numbers here are per T (T=5/6 are not compared: VANL has no T=5 and 11 T=6 graphs).
- Means are heavy-tailed in both arms (graphs with an FFN phase above 12 ms: VANL 40 of 893, CY.1 62 of 894, host stalls); hence the per-graph medians and the graph-clustered standard errors above. One window per variant, 15 s, greedy trajectories differ a little: shapes, not confidence intervals of an A/B.
- CL.2/CY.1 are one binary, CL.1/CE.1/CT.1 the earlier release-package binary; the F-class kernel durations agree between them (V_DN T=3 18.7 .. 19.7 us).
- Stream labels are ranks by first appearance in the layer: `s0` is the stream of the doorbell kernel. In CT.1/CY.1/VANL the routed chain (`EQ` .. `AH`) is on `s1`, the shared chain and the combine on `s0` (the join is the combine); in CL.2 everything is `s0`.

## 2. Timeline of the FFN phase

Layers of class F (device chain only), GDN layers, window rows T=3, p50 start after the doorbell / duration / gap before the kernel (us) / stream. `ffn_phase_timeline.py timeline`; the other T and the QSA layers are in appendix A.

### gdn T=3 class F (p50 start / duration / gap before / stream, us; n = layers)
| role | CL.2 (n=4533) | CT.1 (n=2592) | CY.1 (n=5118) | VANL (n=2127) |
| --- | --- | --- | --- | --- |
| DB | 0.0 / 2.8 / 0.0 / s0 | 0.0 / 2.9 / 0.0 / s0 | 0.0 / 2.9 / 0.0 / s0 | 0.0 / 2.3 / 0.0 / s0 |
| EQ | 18.9 / 0.9 / 16.0 / s0 | 3.0 / 1.1 / 0.1 / s1 | 3.0 / 1.1 / 0.1 / s1 | 2.4 / 1.1 / 0.1 / s1 |
| WA | 20.0 / 2.2 / 0.1 / s0 | 4.4 / 3.0 / 0.2 / s1 | 4.4 / 3.0 / 0.2 / s1 | 3.7 / 1.7 / 0.2 / s1 |
| PC | - | - | - | 5.8 / 3.1 / 0.1 / s1 |
| V_GU | 22.3 / 22.9 / 0.1 / s0 | 7.5 / 23.7 / 0.1 / s1 | 7.5 / 23.3 / 0.1 / s1 | 9.0 / 25.6 / 0.1 / s1 |
| V_DN | 45.3 / 18.7 / 0.1 / s0 | 31.5 / 19.7 / 0.1 / s1 | 31.0 / 19.3 / 0.1 / s1 | 34.9 / 14.2 / 0.1 / s1 |
| WB | 63.9 / 1.3 / 0.1 / s0 | 51.5 / 2.3 / 0.1 / s1 | 50.2 / 2.3 / 0.1 / s1 | 49.2 / 2.2 / 0.1 / s1 |
| FB | - | - | - | 51.5 / 1.6 / 0.1 / s1 |
| P_GU | 65.4 / 1.0 / 0.1 / s0 | 53.8 / 1.1 / 0.1 / s1 | 52.6 / 1.1 / 0.1 / s1 | 53.4 / 0.7 / 0.1 / s1 |
| P_DN | 66.5 / 4.9 / 0.1 / s0 | 55.1 / 5.5 / 0.1 / s1 | 53.8 / 5.5 / 0.1 / s1 | 54.2 / 0.7 / 0.1 / s1 |
| WM | 71.5 / 1.3 / 0.1 / s0 | 60.5 / 1.4 / 0.1 / s1 | 59.4 / 1.4 / 0.1 / s1 | 55.0 / 1.3 / 0.1 / s1 |
| CR | 73.0 / 1.3 / 0.1 / s0 | 62.0 / 1.3 / 0.1 / s1 | 61.0 / 1.3 / 0.1 / s1 | 56.5 / 1.7 / 0.1 / s1 |
| AH | 74.5 / 1.2 / 0.1 / s0 | 63.5 / 1.3 / 0.1 / s1 | 62.4 / 1.3 / 0.1 / s1 | 59.1 / 1.3 / 0.1 / s1 |
| CB | 75.8 / 1.4 / 0.1 / s0 | 65.0 / 1.5 / 0.1 / s0 | 63.8 / 1.5 / 0.1 / s0 | 60.5 / 1.2 / 0.1 / s0 |
| phase end (add_hits end) | 75.7 | 64.9 | 63.7 | 60.4 |
| shared chain length / slack before combine / share ending after add_hits | 15.8 / 56.9 / 0.0% | 53.4 / 9.0 / 0.0% | 53.0 / 8.8 / 0.0% | 46.2 / 10.8 / 0.0% |

QSA layers at T=3 differ by 1-3 us (`DB` p50 3.0 us in CY.1 against 6.6 in VANL: the doorbell kernel takes about 7.5 us in the layer after a layer with a PCIe leg and about 3 us otherwise, in both arms; the QSA class-F sample of VANL has more such layers; table in appendix A). Reading the table:

1. **There is no idle time between kernels.** The p50 gap before every kernel is 0.1-0.2 us in all four columns (except the first kernel and `EQ` in CL.2, which is the serial shared chain), and the sum of the gaps of the chain is -0.001 .. -0.004 ms per graph LEL minus VANL (cause c below). VANL's graph is not tighter than ours.
2. **CL.2 (serial shared expert) loses 16 us before the first routed kernel** (`EQ` starts 18.9 us after the doorbell, 3.0 in CT.1/CY.1, 2.4 in VANL): the shared chain (15.8 us standing alone) sits in front of the routed chain. With the fork (`CT.1`, `CY.1`) the routed chain starts 3.0 us after the doorbell and the shared chain (53 us long because it runs beside the experts, VANL 46 us) ends before the combine in every class-F layer: share of layers where it ends after `add_hits` 0.0 %, slack before the combine p50 8.8 us (GDN T=3), 4.1 us at T=2, 10.2 us at T=4.
3. **V4b is already in place.** The structure "routed chain on its own stream, shared chain beside it, join in the combine" is what `SIDE_SHARED` records (`side_shared_expert.rs`: `side_fork(0)` after the doorbell, `side_join(0)` before the combine). In `CT.1`/`CY.1` the stream pattern is the one of VANL (`EQ`..`AH` on `s1`, `CB` on `s0`). There is nothing left to move to a side stream in the FFN half; the plan wait, VRAM experts, wait B, PCIe pass, wait M, copy rows and `add_hits` are already one chain on their own stream.
4. **Kernel durations in the F chain (GDN, T=3, CY.1 against VANL):** gate/up `V_GU` 23.3 against 25.6 us (LEL faster by 2.3), **down `V_DN` 19.3 against 14.2 us (LEL slower by 5.1)**, wait A + plan copy 3.0 against 1.7 + 3.1 (LEL one kernel, faster by 1.8), `CR` copy rows 1.3 against 1.7, `WB` 2.3 against 2.2; **the PCIe-tier pass `P_GU` + `P_DN` is 1.1 + 5.5 = 6.6 us in LEL against `FB` 1.6 + 0.7 + 0.7 = 3.0 in VANL**: LEL launches the PCIe pass with the full `cap` grid (320 x cap blocks for the down) every layer although the tier plan has no PCIe group, VANL with 4 block rows (`kPcieGroupRows`, `verify.cpp:2180`) and the down kernel's own group stride. The pair of columns repeats at T=2 (V_DN 15.0 against 11.6) and T=4 (24.1 against 16.7).
5. The V_DN difference is a property of the kernel, not of the window: for each of the 48 layers separately (class F, T=3, same formats) LEL's `window_moe_down_20/_42` is slower by +4.2 .. +6.2 us in all 48 layers and `sm120_moe_gu_swiglu_*` is faster by 1.2 .. 4.7 us (sums over the layers: gate/up -148 us, down +245 us). It also shows in CL.2, where the shared chain is not running beside it (18.7 against 14.3 us). This contradicts the ledger row K11 ("at equal entry counts LEL is faster"): the 13.6 us quoted for `window_moe_down_20` is consistent with a mean over the VRAM pass (19.3 us) and the empty PCIe pass (5.5 us) at T=3 (12.4 us; inference, the ledger does not say how the cell was built).

Layers with waits (class C = CPU leg only, class X = PCIe leg), GDN, T=3, CL.2 / CY.1 / VANL:

### gdn T=3 class C (p50 start / duration / gap before / stream, us; n = layers)
| role | CL.2 (n=2855) | CY.1 (n=3260) | VANL (n=681) |
| --- | --- | --- | --- |
| DB | 0.0 / 2.9 / 0.0 / s0 | 0.0 / 2.9 / 0.0 / s0 | 0.0 / 3.6 / 0.0 / s0 |
| EQ | 18.9 / 0.9 / 16.0 / s0 | 3.0 / 1.1 / 0.1 / s1 | 3.7 / 1.1 / 0.1 / s1 |
| WA | 20.0 / 2.3 / 0.1 / s0 | 4.4 / 3.1 / 0.2 / s1 | 5.1 / 1.7 / 0.2 / s1 |
| PC | - | - | 7.2 / 3.2 / 0.1 / s1 |
| V_GU | 22.4 / 22.7 / 0.1 / s0 | 7.6 / 23.1 / 0.1 / s1 | 10.6 / 24.9 / 0.1 / s1 |
| V_DN | 45.7 / 18.7 / 0.1 / s0 | 31.2 / 19.3 / 0.1 / s1 | 36.1 / 13.9 / 0.1 / s1 |
| WB | 64.7 / 1.3 / 0.1 / s0 | 50.4 / 2.3 / 0.1 / s1 | 50.3 / 2.2 / 0.1 / s1 |
| FB | - | - | 52.6 / 1.6 / 0.1 / s1 |
| P_GU | 66.2 / 1.0 / 0.1 / s0 | 52.9 / 1.1 / 0.1 / s1 | 54.5 / 0.7 / 0.1 / s1 |
| P_DN | 67.3 / 4.9 / 0.1 / s0 | 54.1 / 5.5 / 0.1 / s1 | 55.3 / 0.7 / 0.1 / s1 |
| WM | 72.3 / 35.6 / 0.1 / s0 | 59.6 / 44.4 / 0.1 / s1 | 56.1 / 32.5 / 0.1 / s1 |
| CR | 105.0 / 2.9 / 0.1 / s0 | 102.3 / 2.9 / 0.1 / s1 | 87.5 / 12.1 / 0.1 / s1 |
| AH | 107.9 / 1.2 / 0.1 / s0 | 105.3 / 1.3 / 0.1 / s1 | 96.6 / 1.3 / 0.1 / s1 |
| CB | 109.2 / 1.4 / 0.1 / s0 | 106.8 / 1.5 / 0.1 / s0 | 98.0 / 1.2 / 0.1 / s0 |
| phase end (add_hits end) | 109.1 | 106.7 | 97.9 |
| shared chain length / slack before combine / share ending after add_hits | 15.8 / 89.7 / 0.0% | 52.5 / 52.4 / 0.0% | 45.0 / 49.0 / 0.0% |

### gdn T=3 class X (p50 start / duration / gap before / stream, us; n = layers)
| role | CL.2 (n=1072) | CY.1 (n=1450) | VANL (n=504) |
| --- | --- | --- | --- |
| DB | 0.0 / 4.6 / 0.0 / s0 | 0.0 / 4.8 / 0.0 / s0 | 0.0 / 3.6 / 0.0 / s0 |
| EQ | 21.6 / 1.0 / 16.1 / s0 | 4.9 / 1.2 / 0.1 / s1 | 3.8 / 1.1 / 0.1 / s1 |
| WA | 22.7 / 10.2 / 0.1 / s0 | 6.3 / 5.3 / 0.2 / s1 | 5.1 / 1.9 / 0.2 / s1 |
| PC | - | - | 7.3 / 3.3 / 0.1 / s1 |
| V_GU | 31.6 / 20.6 / 0.1 / s0 | 13.0 / 20.5 / 0.1 / s1 | 10.7 / 23.6 / 0.1 / s1 |
| V_DN | 52.5 / 18.0 / 0.1 / s0 | 32.7 / 17.6 / 0.1 / s1 | 35.3 / 13.1 / 0.1 / s1 |
| WB | 70.5 / 48.9 / 0.1 / s0 | 50.0 / 58.8 / 0.1 / s1 | 48.6 / 2.2 / 0.1 / s1 |
| FB | - | - | 50.9 / 73.6 / 0.1 / s1 |
| P_GU | 119.7 / 6.5 / 0.1 / s0 | 113.9 / 6.9 / 0.1 / s1 | 126.7 / 6.2 / 0.1 / s1 |
| P_DN | 126.2 / 5.6 / 0.1 / s0 | 121.0 / 5.0 / 0.1 / s1 | 133.2 / 2.3 / 0.1 / s1 |
| WM | 131.6 / 117.9 / 0.1 / s0 | 126.4 / 116.1 / 0.1 / s1 | 135.5 / 24.2 / 0.1 / s1 |
| CR | 264.3 / 3.7 / 0.1 / s0 | 264.3 / 3.8 / 0.1 / s1 | 159.1 / 14.2 / 0.1 / s1 |
| AH | 268.2 / 1.2 / 0.1 / s0 | 268.1 / 1.3 / 0.1 / s1 | 171.6 / 1.3 / 0.1 / s1 |
| CB | 269.4 / 1.4 / 0.1 / s0 | 269.5 / 1.5 / 0.1 / s0 | 173.1 / 1.2 / 0.1 / s0 |
| phase end (add_hits end) | 269.3 | 269.4 | 173.0 |
| shared chain length / slack before combine / share ending after add_hits | 15.9 / 247.8 / 0.0% | 49.2 / 213.7 / 0.0% | 44.3 / 123.6 / 0.0% |

In waiting layers the phase is decided by the end of wait M, not by the chain before it: `WM` starts at 60 us (C) in CY.1 against 56 us in VANL, but ends at 104 against 87 us (the CPU rows arrive); in X layers the PCIe copies have landed at about the same time in both arms (`WB` ends 109 us in CY.1, `fetch_blobs` ends 124.5 us in VANL) while the CPU rows arrive at 260 us against 163 us.

## 3. The loss, split into the causes (a)-(e)

All values are ms per verify graph, LEL minus VANL, T-matched; the F-class buckets add up to "within F" (`ffn_phase_timeline.py loss VANL.json.gz CL.2.json.gz CY.1.json.gz`, 36 GDN + 12 QSA layers at VANL's class-F share; us per F layer = ms x 1000 / (48 x VANL F share)).

| cause | source row (kernel/segment) | CL.2 T=2 | CL.2 T=3 | CL.2 T=4 | CY.1 T=2 | CY.1 T=3 | CY.1 T=4 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| (a) order/number of kernels | plan wait + plan copy: one fused kernel in LEL, two in VANL | -0.153 | -0.157 | -0.112 | -0.116 | -0.120 | -0.067 |
| (a) | PCIe region: `WB`, `P_GU`, `P_DN` (full-grid, empty) against `WB`, `FB`, tiny passes | +0.012 | +0.057 | +0.092 | +0.071 | +0.116 | +0.138 |
| (b) parallel streams | shared expert in front of the routed chain (doorbell end to `EQ` start) | +0.481 | +0.489 | +0.441 | 0.000 | 0.000 | 0.000 |
| (c) idle gaps | gaps before `V_GU`, `V_DN`, `WM`, `CR`, `AH` | -0.001 | -0.002 | -0.004 | 0.000 | -0.001 | -0.003 |
| (d) kernel durations | `V_GU` (faster in LEL) | -0.120 | -0.106 | -0.131 | -0.097 | -0.094 | -0.100 |
| (d) | `V_DN` (slower in LEL) | +0.084 | +0.135 | +0.164 | +0.106 | +0.155 | +0.193 |
| (d) | `CR` copy rows (faster in LEL) | -0.028 | -0.063 | -0.080 | -0.028 | -0.065 | -0.087 |
| (d) | `DB`, `EQ`, `WM`, `AH` together | +0.007 | +0.001 | +0.009 | +0.027 | +0.018 | +0.017 |
| **device chain, class F ("within F")** | sum of the rows above | **+0.279** | **+0.353** | **+0.377** | **-0.036** | **+0.008** | **+0.091** |
| (e) host/tier: arrival of the CPU rows, class C | end of wait M after the doorbell, same class, same T | +0.434 | +0.303 | +0.286 | +0.447 | +0.260 | +0.169 |
| (e) | same, class X (PCIe leg) | +0.339 | +0.613 | +1.969 | +0.309 | +0.733 | +1.859 |
| (e) tier state | class mix (share of layers with a CPU or PCIe leg) | +0.096 | -0.051 | +0.142 | -0.024 | +0.167 | +1.019 |
| device tail after the arrival | copy rows + `add_hits` in classes C and X (LEL faster) | -0.088 | -0.130 | -0.178 | -0.083 | -0.124 | -0.177 |
| **difference** | LEL minus VANL, 1 se | **+1.060** (0.225) | **+1.088** (0.214) | **+2.595** (0.482) | **+0.613** (0.217) | **+1.043** (0.224) | **+2.960** (0.564) |

(The sum of the rows (a)-(d) is "within F"; "within F" + arrival C + arrival X + tail + mix = difference.) In us per F layer (both kinds, CY.1 T=3): plan wait -3.9, PCIe region +3.8, `V_GU` -3.0, `V_DN` +5.1, `CR` -2.1, the rest +0.5: the F chain is within +0.3 us of VANL.

What the table says, cause by cause:

- **(a) order and number of kernels:** a wash. LEL saves one kernel in front of the experts (wait A + plan copy fused: -0.07 .. -0.16 ms, -4 us per F layer) and spends part of it again on the empty PCIe pass (+0.01 .. +0.14 ms, +4 us per F layer). Together -0.14 .. +0.07 ms.
- **(b) streams that are parallel in VANL and serial in LEL:** +0.44 .. +0.49 ms in the control (this is V4/V4a), **zero with the fork**. No other serial section is left in the FFN half; V4b is a duplicate of V4a (section 4.0).
- **(c) idle gaps:** none (-0.004 .. 0.000 ms).
- **(d) kernel durations:** `V_GU` -0.09 .. -0.13 and `CR` -0.03 .. -0.09 in our favour, `V_DN` +0.08 .. +0.19 against us; net -0.06 .. -0.03 ms in CL.2 and +0.01 .. +0.02 ms in CY.1. This is the part the device can still work on (section 4).
- **(e) expert-tier state:** the arrival of the CPU rows, +0.76 / +0.99 / +2.03 ms at T=2/3/4 in CY.1, is the loss. It is the same size in every LEL window (+0.79 .. +1.11 ms at the own T mixes), with and without side streams, and it comes with a different class mix in each session (mix +0.04 .. +1.05).

Arrival evidence (`ffn_phase_timeline.py arrival`; p50, us after the doorbell start; all layers of both kinds; PCIe landing = end of `WB` in LEL, end of `fetch_blobs`/`rebase_ptrs` in VANL):

| T | class | CY.1 share | landing | **M end** | tail | VANL share | landing | **M end** | tail |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | F | 62.0 % | 42.0 | 49.7 | 2.7 | 65.2 % | 45.0 | 48.1 | 2.9 |
| 2 | C | 29.7 % | 41.7 | **100.3** | 4.3 | 24.3 % | 45.3 | **65.0** | 7.2 |
| 2 | X | 8.3 % | 98.0 | **222.8** | 4.9 | 10.5 % | 116.3 | **153.7** | 7.4 |
| 3 | F | 54.1 % | 52.7 | 61.2 | 2.8 | 63.9 % | 53.7 | 56.8 | 3.2 |
| 3 | C | 32.4 % | 53.1 | **104.1** | 4.4 | 21.1 % | 54.5 | **87.0** | 15.2 |
| 3 | X | 13.5 % | 113.8 | **260.3** | 5.3 | 15.0 % | 127.6 | **162.6** | 15.7 |
| 4 | F | 38.2 % | 61.9 | 72.1 | 2.8 | 55.7 % | 61.6 | 64.7 | 3.3 |
| 4 | C | 31.3 % | 62.2 | **113.2** | 4.5 | 17.9 % | 62.8 | **99.8** | 15.6 |
| 4 | X | 30.5 % | 163.6 | **299.2** | 5.6 | 26.4 % | 139.6 | **181.2** | 16.0 |

- In class C, with no PCIe leg at all, the CPU rows arrive 35 / 17 / 13 us later in LEL at T=2/3/4. LEL's arrival is about 100 us at every T (100 / 104 / 113), VANL's grows with T (65 / 87 / 100): a fixed latency of about 35 us at the low T and work-proportional beyond, not a device property.
- In class X the PCIe leg lands as early in LEL as in VANL at T=2/3 (98 / 114 against 116 / 128 us; 164 against 140 at T=4), but the CPU rows arrive 125 / 147 / 136 us after the landing in LEL against 37 / 35 / 42 in VANL; the end of wait M is later by 69 / 98 / 118 us.
- The device is faster after the arrival: the tail (copy rows, `add_hits`) is 2.7-5.6 us in LEL against 2.9-16 us in VANL (VANL's `copy_rows_from_mapped` takes 12-15 us in waiting layers, LEL's 2.9-3.8).
- The host-call hypothesis "the DMA submit of the PCIe copies sits in front of the CPU leg on the host thread" (`publish_gpu_plan` runs `raise_after_staging` before the CPU share is written) is **not** supported by the API records: the `cuMemcpyBatchAsync_v2` call starts 12.6 us (p50) after the doorbell and lasts 4.8 us (p50; CY.1, 7133 calls). Whatever delays the CPU rows is not the submit.
- The same excess shows in every layer group (M end of class C at T=2: LEL 90-114 us in each group of six layers against VANL 62-85), and LEL has more non-F layers in 7 of the 8 groups of six layers (+8 .. +15 points; 36-72 % against 22-57 % at T=3).

## 4. Design

### 4.0 What is not to be built

- **V4b (routed experts, `add_hits`, CPU wait on their own branch):** exists. `SIDE_SHARED` is that structure seen from the other side (fork after the doorbell, join before the combine), the windows `CT.1`/`CY.1` show the VANL stream pattern and zero serial time in front of the routed chain, and nothing else in the FFN half is serial with it. Close V4b as done by V4a.
- **Splitting the window into two groups (`groups == 2`, the recorder supports it) to hide the wait:** not proposed. It could hide part of the 1.7-2.4 ms of device idle per graph, but every kernel of the mixer and the experts runs twice with half the rows (weights are read twice, launches double); vanilla's default is one group and the mixer phase alone is about 6 ms. No data here to size it.
- **Idle-time L2 prefetch of the next layer's weights during wait M, speculative routing one layer ahead:** not proposed (no data; the first is a pure device idea worth a micro-benchmark only after the host gap is understood).

### 4.1 Device options that remain (all opt-in, default OFF)

The device chain of class-F layers is at parity (-0.010 ms at the own T mix); these items make it faster than VANL's, and the tail ones help every layer. Values are an estimate from the CY.1 window with the slack model of `ffn_phase_timeline.py whatif`: a saving before a wait is absorbed by that wait's idle time, a saving after the last wait counts fully, and no saving exceeds the slack of the shared-expert side chain (once the routed chain is shorter than it, the combine waits for it; slack p50 4.1 / 8.8 / 10.2 us at T=2/3/4).

No pure stream-structure change is left to propose (bitwise-safe by construction); all three items below change kernels and need a probe before the identity job.

| id | switch | change | where | expected, us per layer averaged over all layers (ms per graph) at T=2 / 3 / 4 | identity |
| --- | --- | --- | --- | --- | --- |
| D1 | `LELEKA_SM120_DOWN_SUB16` | the down projection of the routed experts with upstream's group-strided sub8/sub16 kernel, grid 80 (type 20) or 160 (type 42) x block rows; the PCIe pass with 4 block rows (`kPcieGroupRows`), the gate/up of the PCIe pass with grid.y 4 (the fused kernel already strides) | new sealed asset `sm120_down_sub16.cu/.ptx` (port of `native_down_multi_kernel<TD, SUB_DOWN>`, `iq_kernels.cu:2130`), planner `GroupPlan::down` and `GroupPlan::fused_gate_up` in `original_verify_window_moe/plan_expert_groups.rs` | VRAM pass 1.7 / 2.4 / 2.4 (0.082 / 0.114 / 0.116); PCIe pass down 1.5 / 2.3 / 2.1 (0.072 / 0.108 / 0.101); PCIe pass gate/up grid 0.3 / 0.2 / 0.2 (0.016 / 0.009 / 0.011) | **needs a probe**: a different lane layout (8 lanes for K=40, 16 for Q2_0) than the literal `row_dot` of `window_moe_down_<T>`; bit-equality is upstream's design aim (GU_SWIGLU's sub16 was byte-equal in `sm120_probe gu`) but not shown for down |
| D2 | `LELEKA_SM120_HITS_IN_COMBINE` | `add_hits` folded into the combine (upstream `combine_k10_vec4_hits`, `native_moe.cu:98`, `native_moe_combine_multi_hits_added`), -48 launches per graph | new sealed asset next to `sm120_combine_vec4.cu`; `hit_add` and `combine` in `window_ops_kernels_and_pcie_plan.rs` call a new planner in a new file | 1.2 / 1.3 / 1.3 (0.059 / 0.063 / 0.063), upper bound = the `AH` duration 1.2-1.3 us; the folded combine reads the hit rows and costs a little more | needs a probe: `add_hits` does `parts += hit_out` onto rows the CPU leg zeroed (0 + x = x except x = -0.0); the folded kernel must reproduce the +0.0 |
| D3 | `LELEKA_SM120_WAIT_M_ROWS` | the wait on flag M folded into the copy of the CPU rows (`copy_rows_from_mapped_after`, `verify.cpp:2189`), -48 launches per graph | new entry in a new `.cu` (do not touch `chain_window.cu`); `wait_cpu` and `copy_cpu_rows` in `window_ops_kernels_and_pcie_plan.rs` | 1.3 / 1.1 / 0.9 (0.062 / 0.052 / 0.043): the `WM` floor 1.4-1.6 us in F layers, 0.5 us assumed after a real wait | bitwise by construction (the same copy after the same flag), still a probe for the CPU rows; **risk**: upstream measured -1.5 % decode on a Turing card for this fold ("every row block polls the flag over PCIe"), so it stays OFF until a section delta says otherwise |
| all | | | | **4.2 / 4.8 / 4.7 (0.199 / 0.231 / 0.227)** with the shared-chain cap; 32 % / 22 % / 8 % of the T-matched gap of 0.613 / 1.043 / 2.960 ms | |

Arithmetic of D1 at T=3 (CY.1, GDN): F-layer `V_DN` 19.3 us against 14.2 us in VANL = 5.1 us, F share 52 % -> 2.6 us per layer before the slack model, 2.4 after; the empty PCIe down pass 5.5 us -> 0.7 us (the VANL value) = 4.8 us x 0.52 = 2.5 -> 2.3 us. The row S7 of the ledger (estimate 0.20-0.35 ms) is refined to 0.17-0.23 ms for D1 (VRAM pass 0.08-0.12, PCIe down pass 0.07-0.11, PCIe gate/up 0.01-0.02, T=2..4, before the cap).

If D1 delivers more than the shared chain's slack (4.1 us at T=2), the combine waits for the shared expert and the gain is capped; the follow-up is then D4 (optional, only after D1 is measured): `LELEKA_SM120_SHARED_SWIGLU_QUANT`, the shared expert's `native_swiglu` + `head_quant` as one kernel as VANL's `native_swiglu_quantize_q8_1` (one launch less on a chain that is 53 us long beside the experts).

**How to see them in a CUPTI window** (per graph, 48 layers):
- D1: `window_moe_down_20` / `window_moe_down_42` (2 per layer, 96 per graph; p50 19.3 us VRAM pass and 5.5 us PCIe pass at T=3) replaced by the new down entries (expect about 14 us and about 0.7 us); `sm120_moe_gu_swiglu_*` second launch (1.1 us) with grid.y 4; launches per graph unchanged.
- D2: `add_hits` (48 per graph, 1.3 us) disappears; the combine kernel (`mtp_full_combine` 1.5 us, or `leleka_verify_combine_k10_vec4` with `COMBINE_VEC4`) becomes the `_hits` entry; kernels per graph -48.
- D3: the second `verify_wait_flag_ge` (wait M) and `chain_copy_rows_from_mapped` of each layer become one kernel; kernels per graph -48.
- Each against the profile-set window (`CY.1` binary and switches), same replay request, per T within one variant, F-class layers read with `ffn_phase_timeline.py timeline --cls F`; the section delta is the `phase end` row and the per-role rows, not the end-to-end A/B.

### 4.2 Code tasks for parallel subagents (non-overlapping files)

All in `crates/cuda-driver/src/` unless noted; the hard rules of `verify-step-brief.md` apply (switch resolved in `original_verify_window_sm120.rs`, functions <= 30 lines, files <= 400 lines, `WindowPolicy` grows by the two lines of T0 only, no GPU, PTX that cannot be built here is delivered as `.cu` marked "PTX not built").

- **T0 (scaffold, one small commit, done first by one agent, then the three tasks start from it):** `original_verify_window_sm120.rs` gets one block: `DEFAULT_ON_DOWN_SUB16`, `DEFAULT_ON_HITS_IN_COMBINE`, `DEFAULT_ON_WAIT_M_ROWS` (all false), the `LELEKA_SM120_*` names in `Sm120Switches`/`from_env`/`resolve` with their tests (pattern: `side_qsa_follows_its_own_variable_and_the_master_switch`); a new DTO file `original_verify_window_ffn.rs` with `FfnSwitches { down_sub16, hits_in_combine, wait_m_rows }` (Copy); one field `pub ffn: super::ffn::FfnSwitches` in `WindowPolicy` (`original_verify_window_record.rs`: 398 lines on this base, 400 in the brief, so the +2 lines with the `mode17()` default are the whole headroom) and the one-line hooks in `window_ops_kernels_and_pcie_plan.rs`: `expert_groups` (tier + switches to the planner), `wait_cpu` + `copy_cpu_rows` (call `self.ffn_wait_rows(...)` when the switch is on) and `hit_add` + `combine` (call `self.ffn_hits_combine(...)`), each defined in the task's own file below as an `impl OriginalVerifyWindowOps` method that is a stub (`Err(Error::UnsupportedQwenOperation)`) until the task fills it in. This is what makes the three tasks disjoint.
- **T1, D1 `DOWN_SUB16`:** new `sm120_down_sub16.cu` (+`.ptx`, pinned and sealed like `sm120_gu_swiglu`: `AssetSpec`, `extra-seal-plan.json`, `ptx-sm86/MANIFEST.json` note), new `original_verify_window_down.rs` (asset, entries `sm120_moe_down_20` and `_42` only, the two formats the window uses; `assert_sealed_and_fail_closed` as in `original_verify_window_draft.rs`), edits in `original_verify_window_moe/plan_expert_groups.rs` (`GroupPlan::down`, `fused_gate_up`, `plan_expert_groups`) and `original_verify_window_moe.rs` (`MoeKnobs`, `DOWN_ENTRIES`), probe in `tools/decode-sm120/sm120_probe.cpp` (+`build.sh`): new `down` mode comparing the new kernel with `window_moe_down_<T>` byte for byte on random expert blobs, T 1-8, group counts 0-16, grid.y 4 against cap. The probe decides: if it is not byte-equal the task ends with that finding (no lossy variant).
- **T2, D2 `HITS_IN_COMBINE`:** new `sm120_combine_hits.cu/.ptx` (built on `sm120_combine_vec4.cu` and `combine_k10_vec4_hits`), new `original_verify_window_hits_combine.rs` (`ffn_hits_combine`, planner, asset), probe mode `hits` in `sm120_probe.cpp` **(shared file with T1: T1 owns `sm120_probe.cpp`; T2 adds its probe as a new file `tools/decode-sm120/sm120_probe_hits.cpp` and its line in `build.sh` after T1 has merged)**.
- **T3, D3 `WAIT_M_ROWS`:** new `sm120_wait_copy_rows.cu/.ptx`, new `original_verify_window_wait_rows.rs` (`ffn_wait_rows`: wait M + copy rows as one launch; grid of the existing copy, `T x 10` blocks), probe or unit test for the copied rows with a flag that rises late.
- Orchestrator after merging: identity job (top-16 rows + draft trace, `spd-sqid1` pattern) with each switch alone and all three; a CUPTI window of the profile set + the switches, read with the commands of section 6.

## 5. Not in scope here (host / tier / CPU leg: ledger V5, V7, owner hex-finish)

The loss is the arrival time of the CPU rows and the copy of the tier plan, **+0.94 ms of +0.95 ms** at CY.1's own T mix. Evidence for the owner (section 3): C layers (no PCIe): LEL's CPU rows arrive about 100 us after the doorbell at every T, VANL's 65 / 87 / 100 us; X layers: 125-147 us between the PCIe landing and the CPU rows in LEL against 35-42 us in VANL; 10-15 points more layers with a CPU or PCIe leg in every layer group; tail after the arrival is already 2.7-5.6 us in LEL. Leads that are not tested here and must be A/B'd on the host side: the PCIe/CPU split (LEL `pcie_frac=0.45` fixed, VANL's PcieAuto 0.55 -> 0.40 -> 0.35 in the same replay), the wake-up/pickup latency of the CPU pool (`strata-expert-*` threads, the fixed ~35 us at T=2), tier hit rate (request stats: LEL VRAM 92.6 %, VANL about 93.7 %), the DMA path itself (the API records show the submit is cheap, but the CPU rows still come 125-147 us after the landing; `--pcie-mode kernel` is the vanilla mode and an existing knob, but the DMA mode was chosen on a measured +6..+11 % in an earlier setup, `docs/decode-parity.md`, so it is a test to run, not a recommendation). Files on that side: `original_verify_gpu_plan.rs` + `original_verify_gpu_plan/` (`publish_gpu_plan`, `raise_after_staging`, `dma_options`), `original_verify_schedule/`, the expert pool.

Proposed ledger edits (not made here): V2 `open` -> device part closed at parity with `SIDE_SHARED` (F class -0.010 ms at the own mix), remaining +0.94 ms moved to V5/V7 with the class table above; V4b -> `fixed` (closed by V4a); K11 -> `open` with the per-layer `V_DN` pair (+5.1 us in 48 of 48 layers) and the empty-PCIe-pass cost; S7 -> `fixing` with D1 and the refined estimate 0.17-0.23 ms; D2/D3 new rows.

## 6. Reproduction

```
# on the laptop, from a copy of the scripts; windows stay on the server (read-only, CPU only, nice)
S=scripts/e2e/codex/speed/ffn_phase_timeline.py; R=/data/leleka-e2e/spd-gap/runs
for v in CL.2 CY.1; do cat $S | ssh rnr5090 "nice -n 19 python3 -B - extract $R/verify-new-switches-cupti-windows/$v/win-r29.lct LEL -" > $v.json.gz; done
for v in CL.1 CE.1 CT.1; do cat $S | ssh rnr5090 "nice -n 19 python3 -B - extract $R/cupti/$v/win-r29.lct LEL -" > $v.json.gz; done
cat $S | ssh rnr5090 "nice -n 19 python3 -B - extract $R/cupti/VANL/win-r29.lct VANL -" > VANL.json.gz
python3 $S loss VANL.json.gz CL.2.json.gz CY.1.json.gz        # section 3
python3 $S timeline --kind gdn --t 3 --cls F CL.2.json.gz CT.1.json.gz CY.1.json.gz VANL.json.gz   # section 2
python3 $S arrival CL.2.json.gz CY.1.json.gz VANL.json.gz      # arrival table
python3 $S whatif CY.1.json.gz VANL.json.gz                    # section 4.1
```
The derived `*.json.gz` (about 4 MB each) are not committed; raw CUPTI dumps stay on the server.

## Appendix A. Timelines of class F, other T and kinds

### gdn T=2 class F (p50 start / duration / gap before / stream, us; n = layers)
| role | CL.2 (n=6547) | CT.1 (n=2820) | CY.1 (n=8081) | VANL (n=2224) |
| --- | --- | --- | --- | --- |
| DB | 0.0 / 2.7 / 0.0 / s0 | 0.0 / 2.8 / 0.0 / s0 | 0.0 / 2.7 / 0.0 / s0 | 0.0 / 2.2 / 0.0 / s0 |
| EQ | 18.1 / 1.0 / 15.5 / s0 | 2.9 / 1.1 / 0.1 / s1 | 2.8 / 1.2 / 0.1 / s1 | 2.4 / 1.1 / 0.1 / s1 |
| WA | 19.2 / 2.2 / 0.1 / s0 | 4.2 / 2.9 / 0.2 / s1 | 4.2 / 2.8 / 0.2 / s1 | 3.7 / 1.6 / 0.2 / s1 |
| PC | - | - | - | 5.4 / 3.1 / 0.1 / s1 |
| V_GU | 21.5 / 16.2 / 0.1 / s0 | 7.2 / 17.7 / 0.1 / s1 | 7.2 / 16.8 / 0.1 / s1 | 8.6 / 20.1 / 0.1 / s1 |
| V_DN | 38.0 / 14.3 / 0.1 / s0 | 25.4 / 15.2 / 0.1 / s1 | 24.3 / 15.0 / 0.1 / s1 | 29.0 / 11.6 / 0.1 / s1 |
| WB | 52.4 / 1.3 / 0.1 / s0 | 40.2 / 2.2 / 0.1 / s1 | 39.4 / 2.3 / 0.1 / s1 | 40.9 / 2.2 / 0.1 / s1 |
| FB | - | - | - | 43.3 / 1.6 / 0.1 / s1 |
| P_GU | 53.8 / 0.9 / 0.1 / s0 | 42.7 / 1.5 / 0.1 / s1 | 41.9 / 1.5 / 0.1 / s1 | 45.0 / 0.7 / 0.1 / s1 |
| P_DN | 54.8 / 3.4 / 0.1 / s0 | 44.4 / 3.4 / 0.1 / s1 | 43.9 / 3.4 / 0.1 / s1 | 45.8 / 0.7 / 0.1 / s1 |
| WM | 58.3 / 1.3 / 0.1 / s0 | 48.1 / 1.7 / 0.1 / s1 | 47.6 / 2.1 / 0.1 / s1 | 46.5 / 1.3 / 0.1 / s1 |
| CR | 59.8 / 1.3 / 0.1 / s0 | 50.1 / 1.3 / 0.1 / s1 | 49.7 / 1.3 / 0.1 / s1 | 48.0 / 1.5 / 0.1 / s1 |
| AH | 61.2 / 1.2 / 0.1 / s0 | 51.6 / 1.3 / 0.1 / s1 | 51.1 / 1.2 / 0.1 / s1 | 50.1 / 1.2 / 0.1 / s1 |
| CB | 62.4 / 1.4 / 0.1 / s0 | 53.0 / 1.5 / 0.1 / s0 | 52.4 / 1.5 / 0.1 / s0 | 51.5 / 1.2 / 0.1 / s0 |
| phase end (add_hits end) | 62.3 | 52.9 | 52.4 | 51.4 |
| shared chain length / slack before combine / share ending after add_hits | 15.2 / 44.3 / 0.0% | 44.3 / 6.9 / 0.0% | 44.5 / 4.1 / 0.0% | 37.8 / 10.9 / 0.0% |

### gdn T=4 class F (p50 start / duration / gap before / stream, us; n = layers)
| role | CL.2 (n=1097) | CT.1 (n=1604) | CY.1 (n=705) | VANL (n=11673) |
| --- | --- | --- | --- | --- |
| DB | 0.0 / 3.1 / 0.0 / s0 | 0.0 / 3.2 / 0.0 / s0 | 0.0 / 3.2 / 0.0 / s0 | 0.0 / 2.1 / 0.0 / s0 |
| EQ | 19.7 / 0.9 / 16.6 / s0 | 3.3 / 1.1 / 0.1 / s1 | 3.3 / 1.1 / 0.1 / s1 | 2.2 / 1.1 / 0.1 / s1 |
| WA | 20.8 / 2.2 / 0.1 / s0 | 4.6 / 3.6 / 0.2 / s1 | 4.6 / 3.6 / 0.2 / s1 | 3.6 / 1.9 / 0.2 / s1 |
| PC | - | - | - | 5.8 / 3.1 / 0.1 / s1 |
| V_GU | 23.1 / 24.7 / 0.1 / s0 | 8.4 / 25.7 / 0.1 / s1 | 8.4 / 26.0 / 0.1 / s1 | 9.1 / 30.7 / 0.1 / s1 |
| V_DN | 48.1 / 23.3 / 0.1 / s0 | 34.9 / 23.9 / 0.1 / s1 | 35.1 / 24.1 / 0.1 / s1 | 40.4 / 16.7 / 0.1 / s1 |
| WB | 71.6 / 1.4 / 0.1 / s0 | 59.0 / 2.3 / 0.1 / s1 | 59.1 / 2.3 / 0.1 / s1 | 57.3 / 2.2 / 0.1 / s1 |
| FB | - | - | - | 59.5 / 2.0 / 0.1 / s1 |
| P_GU | 73.1 / 1.2 / 0.1 / s0 | 61.3 / 1.2 / 0.1 / s1 | 61.5 / 1.2 / 0.1 / s1 | 61.4 / 0.7 / 0.1 / s1 |
| P_DN | 74.4 / 6.4 / 0.1 / s0 | 62.8 / 7.0 / 0.1 / s1 | 63.1 / 7.0 / 0.1 / s1 | 62.2 / 0.7 / 0.1 / s1 |
| WM | 80.9 / 1.3 / 0.1 / s0 | 69.7 / 1.3 / 0.1 / s1 | 70.0 / 1.4 / 0.1 / s1 | 63.0 / 1.3 / 0.1 / s1 |
| CR | 82.5 / 1.3 / 0.1 / s0 | 71.3 / 1.3 / 0.1 / s1 | 71.7 / 1.3 / 0.1 / s1 | 64.4 / 1.8 / 0.1 / s1 |
| AH | 84.2 / 1.2 / 0.1 / s0 | 72.8 / 1.4 / 0.1 / s1 | 73.2 / 1.3 / 0.1 / s1 | 68.4 / 1.3 / 0.1 / s1 |
| CB | 85.5 / 1.4 / 0.1 / s0 | 74.2 / 1.5 / 0.1 / s0 | 74.6 / 1.5 / 0.1 / s0 | 69.8 / 1.2 / 0.1 / s0 |
| phase end (add_hits end) | 85.4 | 74.1 | 74.5 | 69.7 |
| shared chain length / slack before combine / share ending after add_hits | 16.4 / 65.6 / 0.0% | 59.6 / 10.5 / 0.0% | 61.5 / 10.2 / 0.0% | 54.8 / 10.6 / 0.0% |

### qsa T=2 class F (p50 start / duration / gap before / stream, us; n = layers)
| role | CL.2 (n=2539) | CT.1 (n=1141) | CY.1 (n=3100) | VANL (n=718) |
| --- | --- | --- | --- | --- |
| DB | 0.0 / 2.8 / 0.0 / s0 | 0.0 / 2.9 / 0.0 / s0 | 0.0 / 2.8 / 0.0 / s0 | 0.0 / 2.3 / 0.0 / s0 |
| EQ | 18.7 / 1.0 / 15.5 / s0 | 3.0 / 1.1 / 0.1 / s1 | 2.9 / 1.1 / 0.1 / s1 | 2.4 / 1.1 / 0.1 / s1 |
| WA | 19.7 / 2.2 / 0.1 / s0 | 4.4 / 2.9 / 0.2 / s1 | 4.3 / 2.8 / 0.2 / s1 | 3.7 / 1.4 / 0.2 / s1 |
| PC | - | - | - | 5.6 / 3.3 / 0.1 / s1 |
| V_GU | 22.1 / 15.0 / 0.1 / s0 | 8.0 / 15.6 / 0.1 / s1 | 7.4 / 15.6 / 0.1 / s1 | 9.0 / 18.6 / 0.1 / s1 |
| V_DN | 39.7 / 14.5 / 0.1 / s0 | 26.5 / 15.3 / 0.1 / s1 | 25.7 / 15.2 / 0.1 / s1 | 30.0 / 11.8 / 0.1 / s1 |
| WB | 53.7 / 1.3 / 0.1 / s0 | 41.6 / 2.3 / 0.1 / s1 | 40.4 / 2.3 / 0.1 / s1 | 41.5 / 2.2 / 0.1 / s1 |
| FB | - | - | - | 43.8 / 1.6 / 0.1 / s1 |
| P_GU | 55.1 / 0.9 / 0.1 / s0 | 44.1 / 1.4 / 0.1 / s1 | 42.9 / 1.4 / 0.1 / s1 | 45.6 / 0.7 / 0.1 / s1 |
| P_DN | 56.2 / 3.4 / 0.1 / s0 | 45.7 / 3.5 / 0.1 / s1 | 44.7 / 3.5 / 0.1 / s1 | 46.4 / 0.7 / 0.1 / s1 |
| WM | 59.7 / 1.3 / 0.1 / s0 | 49.5 / 1.4 / 0.1 / s1 | 48.4 / 1.5 / 0.1 / s1 | 47.1 / 1.3 / 0.1 / s1 |
| CR | 61.2 / 1.3 / 0.1 / s0 | 51.4 / 1.3 / 0.1 / s1 | 50.4 / 1.3 / 0.1 / s1 | 48.6 / 1.5 / 0.1 / s1 |
| AH | 62.5 / 1.2 / 0.1 / s0 | 52.8 / 1.3 / 0.1 / s1 | 51.8 / 1.2 / 0.1 / s1 | 50.6 / 1.2 / 0.1 / s1 |
| CB | 63.8 / 1.4 / 0.1 / s0 | 54.2 / 1.5 / 0.1 / s0 | 53.2 / 1.5 / 0.1 / s0 | 52.0 / 1.2 / 0.1 / s0 |
| phase end (add_hits end) | 63.7 | 54.1 | 53.1 | 51.9 |
| shared chain length / slack before combine / share ending after add_hits | 15.3 / 43.5 / 0.0% | 43.9 / 7.0 / 0.0% | 44.0 / 6.7 / 0.0% | 36.4 / 10.9 / 0.0% |

### qsa T=3 class F (p50 start / duration / gap before / stream, us; n = layers)
| role | CL.2 (n=1784) | CT.1 (n=1075) | CY.1 (n=1970) | VANL (n=695) |
| --- | --- | --- | --- | --- |
| DB | 0.0 / 3.7 / 0.0 / s0 | 0.0 / 3.1 / 0.0 / s0 | 0.0 / 3.0 / 0.0 / s0 | 0.0 / 6.6 / 0.0 / s0 |
| EQ | 20.2 / 0.9 / 16.1 / s0 | 3.2 / 1.1 / 0.1 / s1 | 3.1 / 1.1 / 0.1 / s1 | 6.7 / 1.1 / 0.1 / s1 |
| WA | 21.2 / 2.2 / 0.1 / s0 | 4.5 / 3.1 / 0.2 / s1 | 4.5 / 3.0 / 0.2 / s1 | 8.0 / 1.5 / 0.2 / s1 |
| PC | - | - | - | 9.5 / 3.6 / 0.1 / s1 |
| V_GU | 23.8 / 21.7 / 0.1 / s0 | 8.7 / 22.2 / 0.1 / s1 | 8.1 / 21.2 / 0.1 / s1 | 13.4 / 23.8 / 0.1 / s1 |
| V_DN | 45.9 / 18.9 / 0.1 / s0 | 31.8 / 19.9 / 0.1 / s1 | 31.1 / 19.5 / 0.1 / s1 | 36.5 / 14.5 / 0.1 / s1 |
| WB | 65.2 / 1.3 / 0.1 / s0 | 52.0 / 2.3 / 0.1 / s1 | 51.0 / 2.3 / 0.1 / s1 | 51.4 / 2.2 / 0.1 / s1 |
| FB | - | - | - | 53.7 / 1.6 / 0.1 / s1 |
| P_GU | 66.6 / 1.0 / 0.1 / s0 | 54.8 / 1.1 / 0.1 / s1 | 53.7 / 1.1 / 0.1 / s1 | 55.5 / 0.7 / 0.1 / s1 |
| P_DN | 67.7 / 4.9 / 0.1 / s0 | 56.2 / 5.5 / 0.1 / s1 | 55.0 / 5.5 / 0.1 / s1 | 56.3 / 0.7 / 0.1 / s1 |
| WM | 72.8 / 1.3 / 0.1 / s0 | 61.7 / 1.4 / 0.1 / s1 | 60.6 / 1.4 / 0.1 / s1 | 57.1 / 1.3 / 0.1 / s1 |
| CR | 74.2 / 1.3 / 0.1 / s0 | 63.4 / 1.3 / 0.1 / s1 | 62.3 / 1.3 / 0.1 / s1 | 58.5 / 1.7 / 0.1 / s1 |
| AH | 75.6 / 1.2 / 0.1 / s0 | 64.8 / 1.3 / 0.1 / s1 | 63.7 / 1.3 / 0.1 / s1 | 61.4 / 1.3 / 0.1 / s1 |
| CB | 77.0 / 1.4 / 0.1 / s0 | 66.3 / 1.5 / 0.1 / s0 | 65.2 / 1.5 / 0.1 / s0 | 62.8 / 1.2 / 0.1 / s0 |
| phase end (add_hits end) | 76.9 | 66.2 | 65.1 | 62.8 |
| shared chain length / slack before combine / share ending after add_hits | 15.8 / 56.4 / 0.0% | 53.8 / 8.9 / 0.0% | 53.9 / 8.6 / 0.0% | 45.0 / 10.9 / 0.0% |

### qsa T=4 class F (p50 start / duration / gap before / stream, us; n = layers)
| role | CL.2 (n=438) | CT.1 (n=652) | CY.1 (n=301) | VANL (n=3519) |
| --- | --- | --- | --- | --- |
| DB | 0.0 / 7.6 / 0.0 / s0 | 0.0 / 7.7 / 0.0 / s0 | 0.0 / 7.4 / 0.0 / s0 | 0.0 / 6.5 / 0.0 / s0 |
| EQ | 24.1 / 0.9 / 16.6 / s0 | 7.9 / 1.1 / 0.1 / s1 | 7.5 / 1.1 / 0.1 / s1 | 6.6 / 1.1 / 0.1 / s1 |
| WA | 25.1 / 2.2 / 0.1 / s0 | 9.2 / 3.6 / 0.2 / s1 | 8.8 / 3.6 / 0.2 / s1 | 7.9 / 1.6 / 0.2 / s1 |
| PC | - | - | - | 9.5 / 3.7 / 0.1 / s1 |
| V_GU | 27.4 / 23.3 / 0.1 / s0 | 13.0 / 24.2 / 0.1 / s1 | 12.3 / 24.8 / 0.1 / s1 | 13.6 / 27.1 / 0.1 / s1 |
| V_DN | 50.5 / 23.4 / 0.1 / s0 | 36.7 / 24.1 / 0.1 / s1 | 35.8 / 24.9 / 0.1 / s1 | 40.7 / 17.4 / 0.1 / s1 |
| WB | 73.5 / 1.4 / 0.1 / s0 | 60.9 / 2.3 / 0.1 / s1 | 61.1 / 2.3 / 0.1 / s1 | 58.5 / 2.2 / 0.1 / s1 |
| FB | - | - | - | 60.6 / 2.0 / 0.1 / s1 |
| P_GU | 75.0 / 1.2 / 0.1 / s0 | 63.1 / 1.2 / 0.1 / s1 | 63.5 / 1.2 / 0.1 / s1 | 62.6 / 0.7 / 0.1 / s1 |
| P_DN | 76.3 / 6.4 / 0.1 / s0 | 64.5 / 7.0 / 0.1 / s1 | 64.9 / 7.0 / 0.1 / s1 | 63.4 / 0.7 / 0.1 / s1 |
| WM | 82.8 / 1.3 / 0.1 / s0 | 71.6 / 1.4 / 0.1 / s1 | 71.9 / 1.4 / 0.1 / s1 | 64.2 / 1.3 / 0.1 / s1 |
| CR | 84.4 / 1.3 / 0.1 / s0 | 73.0 / 1.3 / 0.1 / s1 | 73.5 / 1.3 / 0.1 / s1 | 65.6 / 1.8 / 0.1 / s1 |
| AH | 85.8 / 1.2 / 0.1 / s0 | 74.5 / 1.4 / 0.1 / s1 | 74.9 / 1.3 / 0.1 / s1 | 70.0 / 1.3 / 0.1 / s1 |
| CB | 87.1 / 1.4 / 0.1 / s0 | 76.0 / 1.5 / 0.1 / s0 | 76.3 / 1.5 / 0.1 / s0 | 71.4 / 1.2 / 0.1 / s0 |
| phase end (add_hits end) | 87.1 | 75.9 | 76.2 | 71.3 |
| shared chain length / slack before combine / share ending after add_hits | 16.4 / 64.3 / 0.0% | 59.5 / 10.3 / 0.0% | 60.5 / 10.2 / 0.0% | 50.6 / 11.4 / 0.0% |
