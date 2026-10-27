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
| Policy, overlay-aware selection, byte ranges, stager, expert map, scratch ledger, CPU reference expert MLP | `crates/model-format/src/kar_levels.rs`, tests in `crates/model-format/tests/kar_levels/` |
| Planner-vs-driver geometry cross-check | `crates/leleka-runtime/src/model_binding/kar_levels.rs` |
| KAR routed-expert weight SOURCE (verify, map, stage, run) | `crates/leleka-runtime/src/model_binding/kar_expert_source.rs` |
| Binding hook, stage branch, Load wiring | `qwen4exp_input.rs` (`with_kar_expert_source`), `qwen_forward/moe_expert.rs` (`execute_cuda_kar`), `backend.rs` (`NativeBackendConfig::kar_expert_source`) |

Without a configured KAR expert source behaviour is unchanged. Edits to
existing files are module/export lines (`model-format` `lib.rs`/`kar.rs`,
`cuda-driver` `lib.rs`/`ffi.rs` include, `model_binding/mod.rs`), one
`Context` field for the cached module (constructors and `destroy`), the
`ModelBinding` field/builder, a `moe_expert.rs` refactor of the shared-expert
and combine tail into `finish_with_parts` plus a KAR branch, and the
`NativeBackendConfig` field with its Load wiring.

## Wired into the engine

`NativeBackendConfig::kar_expert_source` (pinned base archive, optional
pinned overlay, base/overlay level 2..=5, scratch budget) makes `serve_load`
open `KarExpertSource`: full SHA-256 pin and every payload CRC on the retained
descriptor, the complete 48-layer gate/up/down map with exact shapes, and plan
checks for the first and last expert, all before the binding is published. The
source identity is mixed into the mode digest, the source is refused together
with the optimized MMQ owners, and Load probes the CUDA program so an unpinned
PTX fails at Load. In `MoeExpertStage::execute` the routed experts then come
from `KarExpertSource::routed_mlp` (plan, budget admission, stage from the
archive, one-drain device FFN, finite check); the shared expert, the router
weighting and the combine are the unchanged GGUF path. The MMQ weight cache is
not mixed in: the combination returns an identity error.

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

## Verified

macOS CPU (executed):
- The kernel model reproduces a transcription of `kar_codec::decode_range` bit
  for bit over randomized synthetic records for levels 2..=5, group sizes 32,
  64, 96, 128, 256, 1024, partial last groups, word-unaligned ranges, multi-block
  ranges, expert row windows with odd row lengths, and overlay-style per-archive
  dials. Four deliberate addressing mutations each make the suite fail.
- `strata-control` writes NESTED archives with the production `kar_writer`,
  opens them with the shared inspector and compares kernel-model windows
  bit-for-bit with `kar::decode_tensor_range` (payload CRCs verified).
- f16 widening matches an exact reference and `quant-core` for all 65,536 inputs.
- Selection, overlay consistency, budget ledger, stager (against the reference
  stager), expert-map validation and the CPU reference expert MLP (against an
  f64 recomputation) run in `leleka-model-format` tests.
- Pure `cuda-driver` geometry/admission/pin tests and the planner-vs-driver
  geometry cross-check were executed through a scratch shim crate (outside the
  repository) because `cuda-driver` and `leleka-runtime` no longer build on
  macOS after the source-port import.

Type-checked only (`cargo check --all-targets --target x86_64-unknown-linux-gnu`;
clippy clean for the new files): the Linux-gated driver wrapper, ffi include,
the ignored GPU smokes, the `leleka-runtime` source, binding hook, stage branch
and Load wiring. The runtime-crate unit tests only compile; they were not run.

## Open (needs nvcc and/or a GPU)

- No nvcc build: `kar_decode_levels.cu` (decode, multiply, SwiGLU) has never been
  compiled. It is a hand transcription of the Rust model and `kar_expert.cu`; a
  compile error or a divergence from the model is possible.
- The PTX is a placeholder and `KAR_DECODE_LEVELS_PIN` is zero, so Load with a
  KAR expert source fails closed (`KAR level-decode PTX is not pinned`) until
  the source and PTX digests are frozen after a build and smoke.
- The two ignored GPU smokes (levels 2..=5 exact decode, multiply order, fail
  closed paths, mixed-level expert MLP within a stated tolerance) have never run.
  Device behaviour, including `atomicOr` status handling and the poison paths,
  is unverified.
- The end-to-end token path with a real KAR archive is unexercised: no archive,
  no GPU, no output comparison against the GGUF path, no model-quality result.
- Per-token cost is untouched by design work: each routed expert re-stages three
  windows from the archive and decodes them; there is no resident or cached
  compressed expert bank. No throughput, latency or memory measurement exists.
- Sparse row-id gathers (`kar_decode_rows`) and a fused decode-in-GEMV kernel are
  not implemented; overlay provenance (`model resolve-kar-overlay`) is verified
  outside this code and only its pinned archive SHAs are consumed.
