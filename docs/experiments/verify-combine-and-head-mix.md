# Verify window: vector combine (S11) and multi-token head mix (S9)

Branch `claude/s11-s9-combine-headmix`. Two independent opt-in switches, both off by default, resolved in
`original_verify_window_sm120.rs` (`Sm120Switches`): `LELEKA_SM120_COMBINE_VEC4` and `LELEKA_SM120_HEAD_MIX_MULTI`.
Ledger rows S11, S9 (and R8 for the tail). Nothing was run on a GPU; every claim below is either read from code or marked
"not measured".

## S11: `LELEKA_SM120_COMBINE_VEC4`

* Replaces `mtp_full_combine` (`mtp_original_full_combine.cu`, one thread a column, grid `(n/256, T)`, 256 threads) with
  upstream's `combine_k10_vec4` (`native_moe.cu` 66-93, the non-hits form: our window adds the hits in their own launch)
  as `leleka_verify_combine_k10_vec4` (`sm120_combine_vec4.cu`, one thread a column quartet, grid `(n/4/128, T)`, 128
  threads, float4 loads of ten parts rows and the shared row, one float4 store).
* Arithmetic. The sealed scalar PTX of a column is one `mul.f32` (first product, rounded), nine `fma.rn.f32` in expert
  order (the compiler contracted `sum += p * w`), one `add.f32` of the shared row. The vector kernel spells exactly that
  per component (`p0 * w0`, nine `fmaf`, one add). The four components of a float4 are four independent columns, so the
  vector width changes no per-element operation. The PTX has 4 `mul.f32`, 36 `fma.rn.f32`, 4 `add.f32`, no `.ftz`, no
  approximate or divide ops (unit test `the_vector_kernel_has_the_arithmetic_shape_of_the_scalar_one`).
* Shape guard (`plan_combine_vec4`): `k == 10`, `n_embd % 4 == 0`, native combine, and parts / shared / output row bases
  16-byte aligned; otherwise the scalar launches are planned, which compute the same words. `batched` keeps its meaning
  (one launch over the group, grid.y = token, else one per row).
* **No launch saving.** The scalar and the vector path are both one launch per layer and group (about 48 per graph), so
  the whole effect is the kernel's own time. The ledger estimate 0.05-0.10 ms would need about 1-2 us saved on each of
  48 launches; the kernel moves about 0.45 MB (T = 4) that was just written into L2, so it is latency bound, and my
  expectation (unmeasured) is a few tenths of a microsecond per launch, 0.01-0.02 ms per graph. The table of `ledger.md`
  has no CUPTI time for `mtp_full_combine` of ours; read it first: if its mean is about 1.2 us, there is nothing to gain.
* Asset: `sm120_combine_vec4.ptx`, nvcc 13.2.86 (`~/cuda-toolkits/13.2.2` in WSL), `--ptx -O3 -arch=sm_120 -std=c++17
  --fmad=true --ftz=false`; sha256 `0b76676464fb2def53c1baa3a709fb9af16594aeeb285f399d06e09c5b4578a2`; pinned in
  `COMBINE_VEC4.sha`, plan entry in `scripts/gpu-bringup/extra-seal-plan.json` (group `sm120-decode`), sm_86 note in
  `ptx-sm86/MANIFEST.json` ("not built for sm_86 by design"). The recording fails closed with `Original verifier asset
  unsealed: sm120_combine_vec4.ptx` when the pin does not match.

## S9: `LELEKA_SM120_HEAD_MIX_MULTI`

* Upstream `STRATA_HEAD_MIX_MULTI` (`verify.cpp` 301-316, 2327-2345; default on for CUDA there): the final mixer of the
  window's T tokens as one `fused_gr_read_multi` call over `output_hc_*` with `apply = false` and no inject weight,
  instead of the per-token native `gr_read`.
* Ours (`plan_head_mix_multi`, `original_verify_window_gr/plan_head_mix_multi.rs`): the layer read
  (`plan_hc_read`, the very same kernels, variant and chunk decisions) over the head weights, three launches for a
  window within the chunk limit (`chain_gr_split`, one `chain_gr_down_t2w8_nb4`, `chain_gr_up8` on the chain path;
  `mtp_scalar_gr_split`, `mtp_scalar_gr_staged`, `mtp_scalar_gr_up` otherwise) in place of `5 T` launches
  (`mtp_full_gr_norm`, `mtp_full_mmvf256`, `mtp_full_down_silu`, `mtp_full_mmvf160`, `mtp_full_pre_final` per token).
  The head's weights are read once instead of T times (13 MB of bf16 `down` and `up`). No new PTX, no asset, no change to
  `plan_final_write`, quantize, MMVQ or the argmax: `R`, `xn`, `lo`, `rs` use the arena slots of the per-token path and
  `mixed` is the head rows' buffer.
* **Bitwise: by the Original's claim, not by anything I could run.** The multi kernels compute the sums of the native
  per-token `gr_read` in the same order (the Original's `fused_gr_check` asserts it per card; upstream states "bitwise the
  same sums" for this switch). Our layers already use these kernels, with `apply = false` where no pending write exists (layer 0, the PLE layer). What is NOT shown
  on this machine is the byte compare of the multi read against our native per-token chain (the staged down kernel
  against `mtp_full_mmvf256`, `__expf` silu against `mtp_full_down_silu`). `tools/combine-head/combine_head_probe.cpp`
  does exactly that, model-free (T = 1..8, three seeds, chain and fused variants, `mixed`, `lo`, `xn` and the untouched
  tail compared byte for byte). Run it before the identity job.
* Expected section delta: tail after the last layer's `add_hits` (ledger R8 +0.090 ms against vanilla): `5 T - 3`
  launches fewer (about 15 at T 3.6), and T times fewer weight bytes read. Estimate 0.03-0.09 ms, unmeasured.

## What the orchestrator should look at

CUPTI window, per T inside one variant (the same method as `verify-new-switches-cupti-windows`):

| switch | before (kernel names, launches per graph) | after |
| --- | --- | --- |
| COMBINE_VEC4 | `mtp_full_combine` ~48 | `leleka_verify_combine_k10_vec4` ~48 (same count; compare the mean time per launch and the FFN phase) |
| HEAD_MIX_MULTI | `mtp_full_gr_norm`, `mtp_full_mmvf256`, `mtp_full_down_silu`, `mtp_full_mmvf160`, `mtp_full_pre_final`: T each | `chain_gr_split` +1, `chain_gr_down_t2w8_nb4` +1, `chain_gr_up8` +1 (these names also occur 96 times per graph in the layers); the five names above drop to zero for the head. Total launches per graph `-(5 T - 3)`. Section: gap from the last `add_hits` to the head quantize |

Identity: set the env switch only (`LELEKA_SM120_COMBINE_VEC4=1`, `LELEKA_SM120_HEAD_MIX_MULTI=1`, alone and together);
the teacher-forced top-16 rows and the draft trace must be bit-identical, A/A first.

## Files

`sm120_combine_vec4.{cu,ptx}`, `original_verify/original_verify_window_combine_head.rs` (switch DTO `CombineHeadKernels`,
asset, `plan_combine_vec4`, `prepare`), `original_verify_window_gr/plan_head_mix_multi.rs`,
`original_verify_window_gr/plan_hc_read.rs` (`hc_read_of_rows` extracted from `plan_hc_read`),
`original_verify_window_planner.rs` (`Planner::with_combine_head`), `original_verify_window_ops*.rs` (the DTO travels
beside `gdn`), `original_verify_window_sm120.rs` (two fields, two constants), tests beside each, `tools/combine-head/`.