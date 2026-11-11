//! Conversation snapshot, parked-conversation cache and prompt-resume policy:
//! the Rust port of Strata's `ConversationCache` family.
//!
//! The pure policy modules depend on `std` only, so they build and test on any
//! host; the CUDA-owner bindings live next to the session owners in `leleka-runtime`.

pub mod binding;
pub mod buffer;
pub mod cache;
pub mod checked;
#[cfg(test)]
mod golden_cache;
#[cfg(test)]
mod golden_manager;
pub mod kv;
pub mod manager;
#[cfg(test)]
mod manager_tests;
pub use crate::memory;
pub mod model;
pub mod retention;
pub mod snapshot;
#[cfg(test)]
mod snapshot_tests;
pub mod state;
#[cfg(any(test, feature = "testing"))]
pub mod testing;
