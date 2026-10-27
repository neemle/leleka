//! Conversation snapshot, parked-conversation cache and prompt-resume policy:
//! the Rust port of Strata's `ConversationCache` family.
//!
//! The pure policy modules depend on `std` only, so they build and test on any
//! host; the CUDA-owner bindings live next to the session owners.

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
pub mod memory;
pub mod model;
#[cfg(any(test, all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
pub mod original;
pub mod resident;
pub mod retention;
pub mod snapshot;
#[cfg(test)]
mod snapshot_tests;
pub mod state;
#[cfg(test)]
pub(crate) mod testing;
