//! Bounded exact per-matrix LRU metadata. No weight or device capability lives here.
use super::{Error, MoeWeightDescriptor, Result};

pub(super) const MAX_KEYS: usize = 48 * (512 * 3 + 4);
const PER_LAYER: usize = 512 * 3 + 4;
const ABSENT: usize = usize::MAX;
const MAX_PROTECTED: usize = 4;
#[cfg(any(test, all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
const HOST_LIMIT: usize = 16 * 1024 * 1024;

#[derive(Clone, Copy)]
struct Node {
    key: MoeWeightDescriptor,
    age: u64,
}
pub(super) struct LruIndex {
    heap: Vec<Node>,
    positions: Vec<usize>,
    limit: usize,
    last_age: u64,
}
/// Private, non-cloneable metadata preflight. Stable positions storage binds it
/// to this index; any intervening update/removal invalidates age/length binding.
pub(super) struct PreparedUpdates {
    owner: usize,
    old_len: usize,
    old_age: u64,
    nodes: [Option<Node>; 3],
    len: usize,
}

#[cfg(test)]
#[path = "cache_lru_index_sdet.rs"]
mod tests;

#[path = "cache_lru_index/slot_fn.rs"]
mod slot_fn;
#[allow(unused_imports)]
use slot_fn::slot;
#[path = "cache_lru_index/impl_lruindex.rs"]
mod impl_lruindex;
#[path = "cache_lru_index/impl_lruindex_2.rs"]
mod impl_lruindex_2;
