//! Hub of the `PrefixStore` implementation: admission, the consider and commit path, eviction and budget, the
//! statistics and clock, and node scoring each live in a child module over the shared store types.

use super::{
    Block, ByteSize, CHAIN_SEED, Candidate, Consider, HashMap, HashSet, KeptTail, Match, Node, NodePayload,
    PrefixStore, Reject, Scored, Stats, StoreConfig, Tail, chain_step, decayed,
};

mod admit;
mod prefix_store_consider_commit;
mod prefix_store_evict_and_budget;
mod prefix_store_stats_and_clock;
mod scoring;
