//! Conversation snapshot, parked-conversation cache and prompt-resume policy:
//! the Rust port of Strata's `ConversationCache` family.
//!
//! The pure policy modules live in `leleka-engine-core::conversation` and are re-exported here under their old paths;
//! the CUDA-owner bindings live next to the session owners.

#[cfg(test)]
pub(crate) use leleka_engine_core::conversation::testing;
pub use leleka_engine_core::conversation::{
    binding, buffer, cache, checked, kv, manager, model, retention, snapshot, state,
};

pub mod memory;
#[cfg(any(test, all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
pub mod original;
pub mod resident;
