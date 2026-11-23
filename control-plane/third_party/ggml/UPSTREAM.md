# Pinned ggml CPU quantization source

These unmodified source and header files come from `ggml-org/llama.cpp` commit
`3cf03257f219afbe7334045ff7c6a06ac68c627d`, the same commit pinned by
the Strata engine pinned in `third_party/strata/UPSTREAM.md` (its `third_party/ggml/VERSION.txt`).
Their original repository paths are under `ggml/src/` or `ggml/include/`;
`ggml-cpu-impl.h` came from `ggml/src/ggml-cpu/`. `SHA256SUMS` records every
vendored file. The upstream MIT license is in `LICENSE`.

`control-plane/src/ggml_bridge.c` is the local, separate dispatch adapter.
`control-plane/build.rs` links the pinned C implementation statically into
the Rust executable for offline model preparation. Serving does not call this
CPU decoder.
