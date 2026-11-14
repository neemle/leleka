# IQ2_S / IQ3_XXS CPU reference parity

GGUF kind 22 (IQ2_S) and kind 18 (IQ3_XXS) preparation decoding now have
explicit Rust routes. This is a bounded quantization port, not a complete
independent inference engine or a model/GPU qualification. No model, request,
user-agent data or server is used by these synthetic CPU tests.

## Pinned layout and provenance

Actual oracle values come from unchanged vendored GGML C at llama.cpp
`3cf03257f219afbe7334045ff7c6a06ac68c627d`, also pinned by imported Strata
`d9ab8435f654c368c586340d490915f6addf56a3`. Original MIT notice and upstream
records remain [in the crate](../crates/quant-core/LICENSE-GGML) and
[in the GGML provenance](../control-plane/third_party/ggml/UPSTREAM.md).
The production C bridge, compiler arithmetic flags, prior 24 oracle tests
and 13 visitor test functions remain byte-preserved.

IQ2_S: 82 bytes / 256 outputs. FP16 LE header at 0–1, 32 grid low bytes at
2–33, 32 raw sign masks at 34–65, eight packed two-bit grid-high bytes at
66–73, eight two-nibble scales at 74–81. Each eight-output group addresses
one 1024-entry eight-byte grid; two groups share each subscale.
Arithmetic preserves `(d * (0.5 + nibble)) * 0.25`, then magnitude multiply,
then sign multiply, without changing evaluation order.

IQ3_XXS: 98 bytes / 256 outputs. FP16 header at 0–1; 64 byte-sized four-value
grid indexes at 2–65; eight little-endian scale/sign u32 words at 66–97.
Each word has four seven-bit sign-table indexes and one high four-bit scale.
Two grids supply the first/second four values of each eight-output group.
Arithmetic preserves `(d * (0.5 + nibble)) * 0.5`, magnitude, then sign.

An independent test parses only each table declaration from pinned C, checks
its count, serializes little-endian values and hashes the entire byte stream.
These hashes match the independent Rust table provenance gates:

| Table | Bytes | SHA256 |
|---|---:|---|
| IQ2_S grid | 8192 | `e1aa1473412b0552c2174c30ef22ab4073f6a181b85a17056e8249bd2932fd88` |
| IQ3_XXS grid | 1024 | `46e35f5a997efdee6c99ce57854c8a0d4f0ff8ca57e5e8a60c0793ea580acf5d` |
| Sign table | 128 | `a76742a603f8beca5212ecce0f1f02f11a4887fd2f7c8b15aca0ea3eb3380c31` |
| Bit masks | 8 | `5ac9831b2e30eb285ef34f8501620f878432d5c04331ad1ae47f977a83ba41a5` |

All FP16 encodings are admitted as before. NaN classification must match;
every other output, including signed zero and infinity signs, matches exact
bits. Neither grid contains zero magnitudes and `(0.5 + nibble)` is positive:
zero packed fields are valid, but are not a zero multiplicative factor for an
infinite header in these formats. Signed-zero headers are explicitly tested.
NaN payload/sign equivalence is not claimed.

## Independent coverage and counts

Synthetic wire packing, parsed C sign coverage and raw-field bookkeeping do
not call Rust decoder helpers. Every expected numerical value is actual C output.

- All **63,488 finite FP16 headers** for both formats: **32,505,856** comparisons.
- IQ2_S **1024** independent patterns require every grid index at all 32
  eight-value positions, all 256 raw sign masks at each position, both output
  signs at every lane, and all 16 subscale nibbles at every one of 16 positions:
  **262,144** comparisons.
- IQ3_XXS **2048** patterns require every grid index at all 64 four-value
  positions, all 128 sign codes at all 32 groups, both signs at every output
  lane and all 16 scale nibbles at all eight positions: **524,288** comparisons.
- Raw-byte bijections require every byte value at all 80/96 packed-field
  positions respectively: **131,072** comparisons.
- Sixteen finite boundary blocks per format through aligned and deliberately
  unaligned bulk inputs: **16,384** comparisons. Empty/truncated input and
  short/long output reject without changing Rust/C sentinel output.
- All **2048 nonfinite FP16 headers** per format with generated and all-zero
  packed fields preserve NaN class and every non-NaN bit pattern.

Total finite comparisons: **33,439,744**, zero tolerance. This covers separate
header/grid/sign/subscale domains and every field position; it does not exhaust
the full joint header × grid × sign × subscale space or arbitrary packed data.

## Bounded visitor

Only kinds 18/22 gain Rust branches, with geometry agreement checked before
seek. Source cap and other routes are unchanged. Synthetic tensors cross two
callbacks, checking exact C bytes, offsets/slices, bounded buffers, receipts,
no seek/callback for malformed shapes, no partial callback on early/late
truncation and no later read after first/second callback failure. Nonfinite,
signed-zero and zero-field fixtures preserve the pinned C value policy.

```sh
cargo test --locked -p leleka-quant-core
cargo clippy --locked -p leleka-quant-core --all-targets -- -D warnings
cargo test --locked -p leleka-control-plane --lib ggml_bridge::tests -- --test-threads=2
cargo test --locked -p leleka-control-plane --lib gguf_f32_stream::tests
```

## Actual results

Local CPU gates, 2026-10-07, Darwin arm64; Rust 1.99.0
(`b940084d7 2026-09-28`), Apple Clang 21.0.0 (`clang-2100.1.1.101`).
C arithmetic flags and zero tolerance unchanged.

- Standalone quant-core: **36 passed, 0 failed** (eight new tests), all-target
  Clippy with warnings denied, owned formatting/whitespace and dependency tree
  passed. Every Rust grid/sign entry was independently compared with pinned C
  and whole-table canonical byte hashes matched. The one owned private target
  was cleaned (385 files, 19.3 MiB) and its directory removed.
- Actual C reference suite: **30 passed, 0 failed**, including six new tests
  and all 24 prior functions byte-preserved. All **33,439,744** new finite
  exact-bit comparisons passed with zero mismatch; every grid, sign, scale and
  raw-field position coverage assertion passed, as did independent complete C
  table hashes, all nonfinite encodings, zero-field, bulk and shape gates.
  The full suite took 9.46 seconds; this is test runtime, not model throughput.
- Visitor: **15 passed, 0 failed**, including two new tests and 13 prior
  functions byte-preserved. IQ2_S raw chunks were **28,126 / 1,394 bytes**, F32
  **351,232 / 17,408 bytes**. IQ3_XXS raw chunks were **28,126 / 1,666 bytes**,
  F32 **293,888 / 17,408 bytes**. Bounds, source offsets, receipts, no-seek
  malformed-shape behavior, early/late truncation, both callback-abort positions
  and nonfinite/signed-zero/zero-field gates passed.
- Control-plane library/tests Clippy with warnings denied, full formatting,
  diff check and all ten vendored C manifest hashes passed. The normal quant
  dependency tree contains only the independent crate. The coordinated shared
  control-plane target cache was retained; no private control-plane target or
  experimental artifact was created.

No numeric mismatch, tolerance change or quality-gate weakening was observed.

Linux/compiler qualification, real model/GPU inference, model quality and paired
performance are separate. No end-to-end speed or inference-readiness claim.
