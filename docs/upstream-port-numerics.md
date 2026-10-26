# Numerical robustness ported from Strata 41cf05a0 (plan rows 1.1 and 1.2)

Evidence tables are in `docs/upstream-port-plan.md`; this page is the how-to.

## 1.1 q8_1 scale and sum stay finite

A q8_1 block stores `d = amax / 127` and the sum of its 32 activations as fp16. One massive activation (amax above 8.3 million, or a block
sum past 65504) rounds to inf, the dot products then read `inf * 0 = NaN`, and the window ends in `NonFiniteMmqOutput` (upstream: one token
repeated, issue #606). The quantizers now use `strata/kernels/q8_1_finite.hpp` (read from `engine/strata/include`, not modified): `d` and the
sum are clamped to 65504, the codes to +-127, a NaN input keeps a NaN sum. A block that was finite before is stored bit for bit as before.

Sites that carry it (production decode path): `head_quant` (`mtp_original_full_head_native`, `native_head_native`), `mtp_original_quantize`
(`mtp_original_tail`, `mtp_original_full_checks`), `quantize_q8_1_kernel` (`mtp_original_full_head_iq`, `native_head_iq`: input and SwiGLU
output of the routed experts), `chain_swiglu_quant_kernel` (`chain_window`, `LELEKA_CHAIN`). Not changed: the MMQ prompt quantizers
(ggml `quantize_mmq_q8_1`, `mtp_prefill_q8`: upstream did not clamp them) and the Q8_0 quantizers of the CPU-consistent expert path.

### Why the PTX is patched entry by entry

`mtp_original_{tail,full_checks,full_head_iq}.ptx` were built with CUDA 13.0.88, which is not installed anywhere we run; the others with
13.2.86. A recompile renames every hashed anonymous-namespace entry (`_GLOBAL__N__<hash of the compile command>`, which the Rust window code
looks up) and may reorder unrelated kernels. So only the quantizer entries are replaced:

```
bash scripts/q8/rebuild_quantizer_ptx.sh          # nvcc 13.2.86: compile the modified .cu, splice the quantizer entries into the sealed files (scripts/q8/splice_ptx.py)
python3 scripts/q8/repin.py OLD_DIR NEW_DIR NAMES # move the Rust pins and the seal-plan digests to the new bodies
python3 scripts/gpu-bringup/sm86_assets.py build --toolkit ~/cuda-toolkits/13.2.2 --work /tmp/sm86w   # companions + MANIFEST + sm86_table.rs
bash scripts/q8/probe_all.sh OLD_DIR NEW_DIR      # the identity probe on the GPU (tools/q8-probe/q8_probe.cpp)
```

The recipe was checked on the entries that were built with 13.2.86: recompiling the unchanged source gives a `head_quant` entry text identical
to the sealed one. `mtp_original_tail.ptx` and `mtp_original_full_checks.ptx` have no Rust sha pin (only the `UNSEALED` marker is refused).

## 1.2 NaN guard with self-healing

`OriginalSpecController::verify_commit` runs a window from checkpoints it takes first. A verify window whose logits or stage outputs are not
finite (`Error::NonFinite`: `NonFiniteMmqOutput` from the window's finite guards, STRA-235) used to abort: both checkpoints restored, the
request fails. With the guard on, the same restore is followed by running the round again, up to `retries` times (default 2); only
`NonFinite` is retried, a restore that fails ends the healing with the original error, and a window that stays non-finite fails the request
as before. Nothing of a window is committed or emitted before it passed, so a healed round is indistinguishable from a clean one.

Upstream (`STRATA_NAN_GUARD`, #879) ends the request and has its gateway repeat it from token 0; here the window is repeated, so a request
keeps its place. Not covered: non-finite output in a prefill chunk (the deferred prompt guards poison the CUDA context by design, so there is
nothing to retry on) and a failure after the commit was enqueued.

| switch | meaning |
| --- | --- |
| `LELEKA_ORIGINAL_SERVE_NAN_GUARD=on\|off` | the guard (a profile `engine_env` key); unset = `NanGuard::DEFAULT_ON` |
| `LELEKA_ORIGINAL_SERVE_NAN_GUARD_RETRIES=N` | 0..=8, default 2 |
| `LELEKA_ORIGINAL_SERVE_NAN_INJECT=n[xK]` | debug (upstream `STRATA_NAN_INJECT`): the n-th checked window of the process reads as non-finite K times (default 1) after it ran well, so the path is exercised on a real window |

Every healed or unhealed window is written to stderr (`leleka-serve nan-guard: ...`), counted in `SpecStats` (`healed=` in `DBG spec-stats`) and
published in the telemetry document: `nan_guard.healed_windows`, `nan_guard.unhealed_windows`, `nan_guard.last`.
