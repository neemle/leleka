//! Pure domain of the serving engine (STRA-338 S19). Everything here is model-free and device-free: it builds
//! without CUDA, a clock, the environment or the filesystem, so it is tested without a GPU and reused by every adapter.
//!
//! The modules keep the names and paths they had inside `leleka-runtime`, which re-exports them under the old paths.

pub mod conversation;
pub mod family;
pub mod host_activity;
pub mod memory;
pub mod prefix_cache;
pub mod prompt;
pub mod request;
pub mod spec;
