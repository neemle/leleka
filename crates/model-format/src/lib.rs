//! Backend-independent model-container inspection and indexing.
//!
//! This foundation exposes bounded GGUF metadata and byte geometry. It does
//! not implement dequantization, complete model loading, device allocation or inference.
//! The owned GGUF reader binds digest verification and indexing to one open file;
//! callers must keep that file's contents stable throughout its lifetime.
//! Its only direct dependency is the Rust SHA-256 implementation in `sha2`.

pub mod bulk_read;
pub mod gguf;
pub mod huge_pages;
pub mod qwen4exp;
pub(crate) mod readahead;
pub mod verify_stamp;
pub mod weight_source;

pub mod kar;
pub mod kar_kernel_model;
pub mod kar_levels;
pub mod native_dense_plan;
pub mod pinned_arena_plan;
pub mod ple_reader;
mod settings;
