# KAR level decode on CUDA (levels 2..5) — port status, 2026-10-14

## Scope

An additive Rust-runtime path to decode NESTED KAR records (bit-planes, top-down
nesting) at a runtime level 2..=5 on CUDA, plus the plain F32 row multiply that
`gpu/kar/src/kar_expert.cu` pairs with it. The KAR level is the number of nested
bit-planes read from a record: level `L` indexes the 2^L-entry f16 table with
`L` plane bits (plane 0 is the most significant), times the f16 group scale,
rounded once in binary32. This note records what was verified and what is open.
It makes no performance and no model-quality claim.

## What exists

| Piece | Location |
|---|---|
| Nested record descriptor (`KarNestedRecord`, `KarInspection::nested_records`) | `crates/model-format/src/kar_nested.rs` |
| Literal CPU model of the kernels (window planning, packet layout, thread/block decomposition, plane word and group-scale addressing, argument guard, multiply reduction order) | `crates/model-format/src/kar_kernel_model.rs`, tests in `crates/model-format/tests/kar_kernel_model/` |
| Real-archive cross check against the file-backed CPU oracle | `control-plane/tests/kar_kernel_model.rs` |
| CUDA source (not compiled) | `crates/cuda-driver/src/kar_decode_levels.cu` |
| Placeholder PTX and zero pin (fails closed) | `crates/cuda-driver/src/kar_decode_levels.ptx`, `KAR_DECODE_LEVELS_PIN` |
| Pure geometry, admission, pin and error code | `crates/cuda-driver/src/kar_decode_levels.rs` |
| Linux-gated driver wrapper and ffi include | `kar_decode_levels_gpu.rs`, `kar_decode_levels_ffi.rs` |
| Root-only GPU smoke (`#[ignore]`) | `crates/cuda-driver/src/kar_decode_levels_gpu_smoke.rs` |
| Policy, overlay-aware selection, byte ranges, scratch ledger | `crates/leleka-runtime/src/model_binding/kar_levels.rs` |

Existing behaviour is unchanged. Edits to existing files are limited to module
or export lines (`model-format/src/lib.rs`, `kar.rs`, `cuda-driver/src/lib.rs`,
`ffi.rs`, `model_binding/mod.rs`) and `qwen_ffi::sha256` becoming `pub(super)`.

## Design

A decode request is a flat element range of one record. Only the bytes that
range can touch are staged into a single device packet: the level-`L` book (the
table at f16 index `2^L - 2` of the books section), the scales of the covered
groups, and `L` plane windows. Ranges need not align to words or groups, and the
last group may be partial; `head32 = start % 32` and `head_group = start % group`
carry the sub-word and sub-group phase into the kernel. Levels outside 2..=5,
above the stored plane count, or outside the record's certified dial
(`planes_min..=planes_max`) are refused by the planner, by the host geometry
check and by the device argument guard. Bottom-up nesting is refused.
A policy gives a level per tensor class (routed expert, shared expert, dense
FFN, attention/ssm, embedding, output, other) for the base archive and
separately for an overlay. An overlay record replaces the same-named base
record; it is not additive. Scratch is accounted as packet + decoded F32
weights + input + output + a 4-byte status word, each rounded to 256 bytes.

Fail-closed behaviour: the driver refuses the zero PTX pin before any driver
call; every launch sequence is drained with one `cuCtxSynchronize`; an
uncertain completion poisons the context and leaks the raw-owned argument
tables; a device status word (bad argument, non-finite scale/book, non-finite
product) and a host finite scan both gate returned values.

## Verified (macOS, CPU only)

- The kernel model reproduces a transcription of `kar_codec::decode_range` bit
  for bit over randomized synthetic records for levels 2..=5, group sizes 32,
  64, 96, 128, 256, 1024, partial last groups, word-unaligned ranges, multi-block
  ranges, expert row windows with odd row lengths, and overlay-style per-archive
  dials. Four deliberate addressing mutations each make the suite fail.
- `strata-control` writes NESTED archives with the production `kar_writer`,
  opens them with the shared inspector and compares kernel-model windows
  bit-for-bit with `kar::decode_tensor_range` (payload CRCs verified).
- f16 widening matches an exact reference and `quant-core` for all 65,536 inputs.
- Pure driver geometry, argument admission, pin and constant-drift tests
  (the Rust constants are checked against the `.cu` source text).
- `cargo check --all-targets --target x86_64-unknown-linux-gnu` type-checks the
  Linux-gated wrapper, ffi include and smoke test; clippy is clean on both targets.

## Open

- No nvcc build: `kar_decode_levels.cu` has never been compiled. The `.cu` is a
  hand transcription of the Rust model and `kar_expert.cu`; a compile error or a
  divergence from the model is possible.
- The PTX is a placeholder and `KAR_DECODE_LEVELS_PIN` is zero; Root must build
  with the pinned toolchain, run the smoke, and freeze the source and PTX digests.
- The GPU smoke has never run. Until it passes, device behaviour (including
  bit-exact multiply order, `atomicOr` status handling and context poisoning
  paths) is unverified.
- No stager exists that copies the planned archive ranges from a verified,
  immutable mapping into pinned host memory and the device packet; the planner
  only produces the ranges.
- No integration into expert dispatch, scheduling, caching or the forward pass.
- Sparse row-id gathers (`kar_decode_rows`) and a fused decode-in-GEMV kernel
  are not implemented; the multiply reads a full F32 decode of the window.
- No overlay provenance verification here; use `model resolve-kar-overlay` first.
- No throughput, latency, memory or model-quality measurement exists. Do not read
  the design as an improvement over the C++ `ResidentExpert` path.
