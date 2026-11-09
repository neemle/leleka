# Verify window, QSA layer: fused K/V and indexer append (`LELEKA_SM120_FUSED_QSA_PRELUDE`)

Ledger rows: S10 (batched K/V and indexer append), the append part of K6 (attention role, +0.232 ms per round against
vanilla). Status: implemented, opt-in, default off, **no GPU number exists** (nothing was run; the orchestrator
measures). Sources: `original_verify_window_qsa/fused_prelude.rs` (plans, assets), `original_verify_window_qsa_kv_rows.cu`,
`original_verify_window_qsa_index_rows.cu`, the wiring in `original_verify_window_ops/qsa_prelude_ops.rs`,
`original_verify_window_qsa/qsa_window/qsa_window_prelude_rows.rs` and `qsa_verification_commit/
verify_qsa_journal_index_image.rs`.

## 1. What the graph records today (per QSA layer, 12 per graph, n = window rows of the group)

| # | launch | count | grid x block | what it writes |
|---|--------|-------|--------------|----------------|
| 1 | `qsa_index_k` (bf16 gemv) | 1 | | `idx_raw_L[q][row]` |
| 2 | mmvq K, mmvq V | 2 | | `kcur`, `vcur` |
| 3 | `qsa_k_norm_rope` (`qsa_decode_rms`, `qsa_decode_rope`, fast math) | 2 | | `kcur` in place |
| 4 | `verify_copy_from_mapped_kernel` (tail snapshot, first group only) | 1 | 1 x 256 | `tail_snap[q]` <- index tail |
| 5 | `mtp_original_append` | n | (kv_heads, head_dim/64, 2) x 64 | K and V int8 codes + f16 scales, resident page and host copy |
| 6 | `verify_qsa_append_analytic` | n | 1 x 256 | tail slots, `dead`, pooled key blocks, `block_pos` |

Rows 4 to 6 are `2 n + 1` launches. Vanilla does the same work as `kv_append_q8_steps` (one launch, `kv_append_q8_kernel<true>`)
and `native_qsa_indexer_append_steps` (one launch, `append` with `n_steps`), see `engine/strata/src/kernels/cuda/kv_q8.cu`
and `native_qsa_indexer.cu`; ledger S10: vanilla `append` 12 x 3.0 us and `kv_append_q8` 14.6 x 2.2 us per round against our
`verify_qsa_append_analytic` 138 x 1.04 us and `mtp_original_append` 49 x 1.6 us (CUPTI, `step-ledger.md` row S10).

## 2. What can be merged bitwise

**K/V rows (row 5): n launches -> 1.** Rows are independent: row j reads only its own `step` row and its own K/V row and
writes its own cell (codes and scales are per row, head and 64-value group; no read-modify-write of a shared scale). The
merged kernel is the Original multi-token form (`kv_append_q8_kernel<true>`, S26 STRATA_LFUSE) with rows along the grid.
One CTA of 256 threads is one (row, K or V, head), its four 64-thread quarters are four 64-value groups, so each group
of 64 values is reduced as in the Original (shuffle max in each warp, `fmaxf` of the two warp values; max is exact), and
the scale, code and stores are the same operations. Precise math, like `mtp_original_kv.cu` (`amax / 127.0f`, `x / sf`
are `div.rn.f32` in both PTX files).

**Tail snapshot + indexer rows (rows 4 and 6): 1 + n launches -> 1.** Row r + 1 reads what row r wrote (tail slots, `dead`,
pooled keys), so the rows are a chain; one CTA of the same 256 threads runs the snapshot copy and then the body of
`verify_qsa_append_analytic` once per row, in order (the same construction as `draft_commit_qsa.cu`, one layer per block).
Fast math like the Original indexer (powf/cosf/sinf approximate). The snapshot reads the tail before any row writes it
(a barrier separates them); a row that only stores into the tail touches no shared memory and only its own column, so it
needs no barrier; a row that closes a block ends with the barrier the single launches had at kernel end.
Only the analytic RoPE variant is fused; with retained angle tables (`verify_qsa_append_table`) the per-row launches stay.

Not merged, and why:

* **`qsa_k_norm_rope` into the K append.** Its output feeds the append directly, but the norm/RoPE kernels are fast math
  (`__powf`, `div.approx`) and the append is precise (`div.rn`): one translation unit cannot be both without rewriting the
  arithmetic by hand, and a mismatch there changes K codes. Not worth the identity risk for 2 launches per layer.
* **One launch for K/V rows and indexer rows.** Saves 1 more launch per layer, but needs one math mode for both halves
  (same objection) and would join the indexer chain to the K/V chain, which `SIDE_QSA` runs on different streams.
* **`qsa_index_k` and the mmvq K/V**: projections, other owners.

## 3. Launches saved

Per graph (12 QSA layers, one row group of n rows): before `12 (2 n + 1)`, after `24`. n = 1: 36 -> 24; n = 4: 108 -> 24;
n = 8: 204 -> 24. Split windows (two groups): the snapshot only before the first group's rows, as today. The saving in
time is not claimed here; the ledger estimate for S10 is 0.05 to 0.10 ms per round (upstream plan, not a measurement).

## 4. Order and the SIDE_QSA branches

The fused launches sit exactly where the launches they replace sit:

* in-line order (`SIDE_QSA` off): K/V rows after `qsa_k_norm_rope` (the `qsa_kv_append` call), indexer launch at the
  `qsa_indexer_append` call; `qsa_tail_snapshot` records nothing (the snapshot is the indexer launch's first step). The
  snapshot used to precede the K/V append; the two touch disjoint memory (`tail_snap`/index tail against the KV pools).
* `SIDE_QSA` on: the indexer launch replaces snapshot + append inside `issue_indexer_chain` (side stream 0, between
  `qsa_index_k` and `qsa_index_q_path`); the K/V rows stay on the capture stream after `qsa_k_norm_rope`. Joins are
  unchanged (`qsa_kv_resolve` joins stream 0, `qsa_decode_attention` joins stream 1).

The four combinations of the two switches therefore record the same dependency edges as before, with fewer nodes.

## 5. Identity argument and risk

* Same arithmetic per output word, argued per kernel above. Checked here without a GPU: the PTX of
  `leleka_verify_qsa_index_rows` has the same count of every floating-point instruction as the Original
  `verify_qsa_append_analytic` entry of `original_verify_qsa.ptx` (add/sub/mul/fma, `rsqrt.approx`, `div.approx`, `ex2`,
  `lg2`, `sin.approx`, `cos.approx`, `shfl.bfly`); `leleka_verify_qsa_kv_rows` has the same `div.rn.f32` (2), `max.f32` (6),
  `abs`, `shfl` (5) and `cvt.rni` as `mtp_original_append` of `mtp_original_kv.ptx`. This is a plausibility check, not a proof.
* Residual risks: (a) a different instruction selection of an identical expression inside a loop (FMA contraction of
  `a * c - z * s`), which the counts above do not show; (b) a block-barrier mistake in the indexer chain; (c) two rows
  of one window with the same position (rows would race in the K/V kernel; the window never does this, positions are
  distinct consecutive cells).
* Gate: `tools/verify-qsa-fused-prelude/prelude_probe.cpp` (model-free, compares every output byte of the literal launches and
  of the fused ones on random inputs, all `pos % 4` phases, `pos == 0`, skipped rows, snapshot on and off, three RoPE
  settings), then the teacher-forced identity job with only `LELEKA_SM120_FUSED_QSA_PRELUDE=1` set.

## 6. Build and seal

Both PTX files were compiled with nvcc 13.2.86 on the server (compile only, `/data/leleka-e2e/spd-gap/ptx-build/
verify-qsa-fused-prelude/`), recompiled once to confirm identical bytes, and pinned (`original_verify_window_qsa/fused_prelude.rs`
`KV_ROWS.sha`, `INDEX_ROWS.sha`); recipes in `scripts/gpu-bringup/extra-seal-plan.json` (group `verify-qsa-prelude`), sm_86
companions are "not built by design" in `ptx-sm86/MANIFEST.json`. The switch resolves off when a pin does not match
(`fused_prelude::resolve`).

## 7. What to look at in the CUPTI window

Before (per QSA layer): `verify_copy_from_mapped_kernel` (1, 256 threads), `mtp_original_append` (n), `verify_qsa_append_analytic`
(n). After: `leleka_verify_qsa_kv_rows` (1 per layer, grid `n * 2 * kv_heads`, 256 threads) and `leleka_verify_qsa_index_rows`
(1 per layer, 1 CTA). Launches per graph from `12 (2 n + 1)` to 24; the section to compare is the QSA role (K6) and the
sum of the three replaced kernels against the two new ones.
