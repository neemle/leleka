//! Conversation snapshot, parked-conversation cache and prompt-resume policy:
//! the Rust port of Strata's `ConversationCache` family.
//!
//! The pure policy modules depend on `std` only, so they build and test on any
//! host; the CUDA-owner bindings live next to the session owners.

pub mod buffer;
pub mod cache;
pub mod checked;
#[cfg(test)]
mod golden_cache;
pub mod kv;
pub mod memory;
pub mod model;
pub mod retention;
pub mod snapshot;
#[cfg(test)]
mod snapshot_tests;
pub mod state;
#[cfg(test)]
pub(crate) mod testing;
