//! Backend-independent model-container inspection and indexing.
//!
//! This foundation exposes bounded GGUF metadata and byte geometry. It does
//! not implement dequantization, model loading, device allocation or inference.
//! Its only direct dependency is the Rust SHA-256 implementation in `sha2`.

pub mod gguf;
