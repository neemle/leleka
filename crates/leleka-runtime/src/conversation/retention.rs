//! Checkpoint-chain retention policy, port of `program/conv_cache.hpp`.
//!
//! The retained checkpoints are a CHAIN: sorted by length, each a prefix of
//! the next (the radix cache's tree collapsed onto the one branch of history a
//! session can hold). The chain's root is the deepest point every request so
//! far shared (in practice the end of the system prompt), so it is PINNED and
//! every other slot rotates by least recent use. With a budget below two slots
//! there is no room to keep root and leaf apart, so the pin switches off and
//! the oldest checkpoint leaves.

/// Index in `stamps` of the chain item to drop once the chain holds more than
/// `cap` items. Pure and deterministic; ties among equally stale leaves go to
/// the earlier index.
pub fn eviction_victim(stamps: &[u64], cap: i64) -> usize {
    if cap < 2 || stamps.len() < 2 {
        return 0; // no room for root and leaf: the pin is off, the oldest leaves
    }
    let mut victim = 1; // the root (0) is pinned; least recent use among the rest
    for i in 2..stamps.len() {
        if stamps[i] < stamps[victim] {
            victim = i;
        }
    }
    victim
}

#[cfg(test)]
mod tests {
    use super::eviction_victim;

    // Ported from conv_cache_test.cpp scenario for scenario.
    #[test]
    fn oldest_leaf_leaves_with_fresh_stamps() {
        assert_eq!(eviction_victim(&[1, 2, 3, 4, 5, 6, 7], 6), 1);
    }

    #[test]
    fn root_with_a_stale_stamp_is_never_the_victim() {
        let v = eviction_victim(&[1, 100, 101, 102, 103, 104, 105], 6);
        assert_eq!(v, 1);
        assert_ne!(v, 0);
    }

    #[test]
    fn a_mount_advances_a_stamp_and_rotation_moves_on() {
        assert_eq!(eviction_victim(&[1, 8, 3, 4, 5, 6, 7], 6), 2);
    }

    #[test]
    fn small_budgets_switch_the_pin_off() {
        let stamps = [1, 90, 91, 92];
        assert_eq!(eviction_victim(&stamps, 2), 1);
        assert_eq!(eviction_victim(&stamps, 1), 0);
        assert_eq!(eviction_victim(&stamps, 0), 0);
        assert_eq!(eviction_victim(&stamps, -5), 0);
        assert_eq!(eviction_victim(&[9], 6), 0);
        assert_eq!(eviction_victim(&[], 6), 0);
    }

    #[test]
    fn ties_pick_the_earlier_index_deterministically() {
        let stamps = [7, 3, 3, 5];
        assert_eq!(eviction_victim(&stamps, 4), 1);
        assert_eq!(eviction_victim(&stamps, 4), 1);
    }
}
