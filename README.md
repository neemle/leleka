# Leleka

Leleka is an independent Rust inference runtime. The first checked-in slice is
the versioned backend boundary in `leleka-backend-api`.

## Current scope

- The API crate defines model identity, backend capabilities, load/generate/
  cancel/unload operations, and typed generation events.
- Generation streams enforce one terminal result and report a producer that
  disappears without completion.
- The crate has no Strata, Python, CUDA, model weights, or inference engine
  dependency. No model family is claimed as implemented yet.

This is the interface foundation, not a runnable model server. NVIDIA engine
integration and real-model/protocol/quality qualification remain future work.

## Development

```sh
cargo test --workspace --locked
cargo clippy --workspace --all-targets --all-features -- -D warnings
```
