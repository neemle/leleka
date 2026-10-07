# Leleka quantization foundation

`leleka-quant-core` extracts the existing IQ3_S CPU decoder and binary16-to-binary32
conversion into an independent Rust crate. Production code uses only the standard
library: no build script, C/FFI, GGML, Strata source/process, Python or CUDA dependency.
`sha2` and `hex` are test-only dependencies for the existing golden checks.
The control plane reexports `iq3_s` and `kar_codec::f16_bits_to_f32`, preserving
all existing preparation and KAR consumer paths. Its separate legacy GGML/build
dependencies remain; this extraction does not make the control plane autonomous.

## Contract and provenance

IQ3_S decoding accepts 110-byte blocks with 256 output elements. It retains the
existing layout, finite-scale rejection, checked output geometry, arithmetic,
pinned grid and golden hashes. `decode_into` processes blocks in order; if a later
block is invalid, earlier output blocks may already have been written. Callers
must handle the error and must not consume a partial result as successful output.
Binary16 conversion preserves the existing signed-zero, subnormal, infinity and
NaN payload bit behavior. Encoding and its rounding helpers remain in KAR.

The grid was imported from `ggml-common.h` at upstream Strata commit
`d9ab8435f654c368c586340d490915f6addf56a3`. Its ggml MIT notice is copied unchanged
in [LICENSE-GGML](LICENSE-GGML); the table's source provenance remains in its
header. The Rust extraction retains the original decoder and helper arithmetic.
No engine file is included or read to build or use this crate.

The existing tests preserve the SHA-256 of the little-endian grid bytes
(`bd1af4945a1717c65610b0284e4628b9a1ba3b306fae3a06f6e5f597356e349f`)
and the mixed-block decoded f32 bytes
(`cfee2753d1b389fe4ee30994ff3387d4400745b8432aeb32cb4d7fced39949ec`).
Independent IEEE 754 boundary encodings additionally check the shared conversion.

## Standalone checks and limits

```sh
cargo fmt --manifest-path crates/quant-core/Cargo.toml --check
cargo clippy --locked -p leleka-quant-core --all-targets -- -D warnings
cargo test --locked -p leleka-quant-core
cargo tree --locked -p leleka-quant-core --edges normal
```

These are bounded CPU preparation primitives and synthetic numerical checks.
They do not implement compute shaders, GPU dispatch, complete model loading,
inference, model quality or performance qualification. Independent C-oracle
checks in the control plane are separate offline tests; they do not add a native
dependency to this crate.
