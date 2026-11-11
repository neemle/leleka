//! The complete chain without a GPU: HTTP client -> `strata-next` router -> `backend_worker` ->
//! `GrpcBackend` -> real HTTP/2 gRPC -> the real `RuntimeServer` -> a scripted engine behind the
//! `Backend` contract. Everything but the engine is the production code path of the Rust runtime
//! stack, so this is the closest thing to `leleka-inference` that runs in `cargo test`.
//!
//! The engine's output is scripted; nothing here says anything about a model.

mod engine_loss;
mod harness;
mod scale_and_prefix;
mod streaming;
