# Leleka model format foundation

`leleka-model-format` exposes the existing bounded GGUF v3 parser as an
independent Rust crate. It depends directly on `sha2` and the standard library;
it has no build script, C/FFI shim, GGML, Strata process/source link, CUDA or
Python dependency. The existing control plane reexports its `gguf` module, so
preparation, inspection, tokenizer extraction and tensor-export consumers keep
their public paths.

The parser and its tests were moved unchanged from `control-plane/src/gguf.rs`.
Tensor block geometry and the legacy Flash-Next metadata guard retain their
upstream references; see [the provenance record](../../docs/upstream.md).
Those helpers inspect metadata and byte layout, not tensor values or inference.
Recognizing a quantization block size is not support for decoding or serving it.

## Contract and limits

- `inspect` validates GGUF v3 header structure and reports metadata/layout.
- `tensor_index` additionally requires known block geometry, checked dimensions,
  alignment, bounded nonoverlapping tensor spans and consistent file bounds.
- `tensor_sha256` hashes one indexed tensor through a fixed 1 MiB buffer.
- `tokenizer_metadata` extracts the existing Qwen35 tokenizer fields after
  header inspection; the separate tokenizer crate implements tokenization.
- `check_flash_next_profile` is the existing specialized metadata admission
  check. It does not validate a complete model, tokenizer or numerical output.

All preexisting bounds/rejections remain unchanged. Path-based functions reopen
the source; callers must keep the verified file stable between inspection and
reading. File length checks do not detect same-size replacement or mutation.
This crate does not yet provide an owned, immutable, digest-bound model-loader
handle. Full-artifact verification, descriptor/tensor/tokenizer binding, memory
admission, GPU allocation, readiness and real-model parity remain separate work.
The current `strata-control` still has its legacy GGML/build dependencies;
extracting this crate does not remove them from that package or its runtime.

## Standalone checks

```sh
cargo test --locked -p leleka-model-format
cargo clippy --locked -p leleka-model-format --all-targets -- -D warnings
cargo tree --locked -p leleka-model-format
```

These are container/parser checks with sanitized synthetic bytes. They do not
establish inference, model quality, GPU operation or performance.
