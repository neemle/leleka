//! Cross-session prefix cache of the serving runtime (`docs/prefix-cache.md`).
//!
//! The model-free parts live here: the block hash chain a router can reproduce ([`hash`]), the content-addressed
//! store with its adaptive admission and eviction ([`store`]), the host-RAM budget ([`budget`]) and the pool
//! summary / `prefix_match` reply ([`summary`]). The device side that fills and restores it is
//! `qwen_forward::original_serve_prefix`.

pub mod budget;
pub mod hash;
pub mod store;
pub mod summary;

pub use hash::{CHAIN_SEED, CHAIN_VERSION, chain, chain_step};
pub use store::{ByteSize, Consider, PolicyParams, PrefixStore, Reject, Stats, StoreConfig};
pub use summary::{PrefixMatch, PrefixSummary};

/// A 64-bit fingerprint of a description string (FNV-1a, finalized like the chain), for the summary's namespace.
pub fn fingerprint(text: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in text.bytes() {
        h ^= u64::from(byte);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    hash::chain_step(h, &[])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_fingerprint_separates_configurations() {
        let a = fingerprint("qwen-iq3-s|block=2048|kv=int8|chain=1");
        assert_eq!(a, fingerprint("qwen-iq3-s|block=2048|kv=int8|chain=1"));
        assert_ne!(a, fingerprint("qwen-iq3-s|block=1024|kv=int8|chain=1"));
        assert_ne!(a, fingerprint("qwen-iq3-s|block=2048|kv=int8|chain=2"));
    }
}
