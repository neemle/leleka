//! What a runtime tells a front router about its prefix cache (`docs/prefix-cache.md`, "Pool protocol").
//!
//! The summary is the list of the cache's checkpoint heads: for each node, the hash-chain value after its last
//! block ([`super::hash`]) and the tokens it covers. A router that hashes a request's prompt with the same chain
//! asks every runtime [`PrefixSummary::match_tokens`] and sends the request to the one with the longest match (ties:
//! the less loaded). The summary is a snapshot; a runtime may have evicted a node since, so a router treats the
//! number as a hint, never as a promise.

use super::hash::CHAIN_VERSION;
use super::store::{ByteSize, PrefixStore, Stats};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Wire version of the summary object.
pub const SUMMARY_VERSION: u32 = 1;

/// One checkpoint head.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Head {
    /// Chain value after the node's last block, 16 lowercase hex digits.
    pub h: String,
    /// Tokens the node covers (a multiple of `block_tokens`).
    pub tokens: u32,
}

/// The counters of [`Stats`] plus the gauges, as sent.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SummaryStats {
    pub requests: u64,
    pub hits: u64,
    pub shared_hits: u64,
    pub misses: u64,
    pub reused_tokens: u64,
    pub prompt_tokens: u64,
    pub admitted: u64,
    pub rejected: u64,
    pub evicted: u64,
}
impl From<&Stats> for SummaryStats {
    fn from(s: &Stats) -> Self {
        Self {
            requests: s.requests,
            hits: s.hits,
            shared_hits: s.shared_hits,
            misses: s.misses,
            reused_tokens: s.reused_tokens,
            prompt_tokens: s.prompt_tokens,
            admitted: s.admitted,
            rejected: s.rejected + s.rejected_after_build,
            evicted: s.evicted,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefixSummary {
    pub version: u32,
    pub chain_version: u32,
    /// Fingerprint of everything that makes two caches interchangeable (model identity, block size, KV format,
    /// chain version), 16 hex digits. A router only compares chain values across runtimes with the same namespace.
    pub namespace: String,
    pub block_tokens: u32,
    pub budget_bytes: u64,
    pub used_bytes: u64,
    pub nodes: u32,
    pub blocks: u32,
    /// `true` when `heads` leaves out nodes (the cache holds more than `max_heads`); the best are kept.
    pub truncated: bool,
    pub heads: Vec<Head>,
    pub stats: SummaryStats,
}

pub fn hex(h: u64) -> String {
    format!("{h:016x}")
}

impl PrefixSummary {
    pub fn build<N: ByteSize, B: ByteSize>(
        store: &PrefixStore<N, B>,
        namespace: u64,
        max_heads: usize,
    ) -> Self {
        let all = store.heads_by_value();
        let truncated = all.len() > max_heads;
        let heads = all
            .into_iter()
            .take(max_heads)
            .map(|(h, tokens)| Head {
                h: hex(h),
                tokens: tokens as u32,
            })
            .collect();
        Self {
            version: SUMMARY_VERSION,
            chain_version: CHAIN_VERSION,
            namespace: hex(namespace),
            block_tokens: store.config().block_tokens as u32,
            budget_bytes: store.config().budget_bytes as u64,
            used_bytes: store.bytes() as u64,
            nodes: store.node_count() as u32,
            blocks: store.block_count() as u32,
            truncated,
            heads,
            stats: SummaryStats::from(store.stats()),
        }
    }

    /// Tokens of the longest cached prefix of a prompt whose chain values (one per full block) are `chain`;
    /// 0 when none of its heads is here.
    pub fn match_tokens(&self, chain: &[u64]) -> u32 {
        let known: HashMap<&str, u32> = self
            .heads
            .iter()
            .map(|h| (h.h.as_str(), h.tokens))
            .collect();
        chain
            .iter()
            .rev()
            .find_map(|h| known.get(hex(*h).as_str()).copied())
            .unwrap_or(0)
    }
}

/// The reply of the `prefix_match` query: how much of a prompt this runtime has cached.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefixMatch {
    pub namespace: String,
    pub block_tokens: u32,
    /// Tokens of the longest cached prefix (0 = none).
    pub cached_tokens: u32,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prefix_cache::hash::chain;
    use crate::prefix_cache::store::{Consider, PolicyParams, StoreConfig};

    struct P(usize);
    impl ByteSize for P {
        fn byte_size(&self) -> usize {
            self.0
        }
    }

    fn filled() -> (PrefixStore<P, P>, Vec<i32>) {
        let mut s = PrefixStore::new(StoreConfig {
            block_tokens: 8,
            budget_bytes: 1 << 20,
            max_nodes: 16,
            policy: PolicyParams::default(),
        });
        let tokens: Vec<i32> = (0..48).collect();
        for k in [2usize, 6] {
            let Consider::Admit(c) = s.consider(&tokens[..k * 8], true, 10, 5) else {
                panic!()
            };
            let blocks = c.missing.iter().map(|j| (*j, P(5))).collect();
            s.commit(c, &tokens[..k * 8], P(10), blocks).unwrap();
        }
        (s, tokens)
    }

    #[test]
    fn a_router_matches_a_prompt_against_the_heads_with_the_same_chain() {
        let (store, tokens) = filled();
        let summary = PrefixSummary::build(&store, 0xabc, 64);
        assert_eq!(
            (
                summary.version,
                summary.block_tokens,
                summary.nodes,
                summary.blocks
            ),
            (1, 8, 2, 6)
        );
        assert_eq!(summary.namespace, "0000000000000abc");
        assert!(!summary.truncated);
        // the router hashes its own prompt: it shares 3 blocks, then diverges
        let mut prompt = tokens.clone();
        prompt[30] = -5;
        assert_eq!(
            summary.match_tokens(&chain(&prompt, 8)),
            16,
            "the node at 2 blocks is the deepest prefix"
        );
        assert_eq!(summary.match_tokens(&chain(&tokens, 8)), 48);
        assert_eq!(summary.match_tokens(&chain(&tokens[..40], 8)), 16);
        assert_eq!(summary.match_tokens(&chain(&[9; 64], 8)), 0);
        assert_eq!(summary.match_tokens(&[]), 0);
        // the store's own query agrees
        assert_eq!(store.prefix_match(&chain(&prompt, 8)), 16);
    }

    #[test]
    fn the_summary_round_trips_as_json_and_truncates_to_the_best_heads() {
        let (store, _) = filled();
        let summary = PrefixSummary::build(&store, 7, 1);
        assert!(summary.truncated);
        assert_eq!(summary.heads.len(), 1);
        let text = serde_json::to_string(&summary).unwrap();
        let back: PrefixSummary = serde_json::from_str(&text).unwrap();
        assert_eq!(back, summary);
        assert!(
            text.contains("\"namespace\":\"0000000000000007\""),
            "{text}"
        );
        let m = PrefixMatch {
            namespace: summary.namespace.clone(),
            block_tokens: 8,
            cached_tokens: 48,
        };
        assert_eq!(
            serde_json::from_str::<PrefixMatch>(&serde_json::to_string(&m).unwrap()).unwrap(),
            m
        );
    }
}
