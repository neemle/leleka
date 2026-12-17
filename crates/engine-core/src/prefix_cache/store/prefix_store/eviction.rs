//! Removal from the prefix store: enforcing the byte budget, aborting a candidate, evicting a node together with the
//! blocks only it covered, orphan release, clearing, and the invariant check.

#[cfg(any(test, feature = "testing"))]
use super::HashMap;
use super::{ByteSize, Candidate, HashSet, Node, PrefixStore, SessionUse};

impl<N: ByteSize, B: ByteSize> PrefixStore<N, B> {
    pub(in super::super) fn enforce_budget(&mut self, fresh: u64, floor: u64) {
        while self.bytes() > self.cfg.budget_bytes || self.nodes.len() > self.cfg.max_nodes {
            let victim = self
                .scores(&HashSet::new(), &HashSet::new(), floor)
                .into_iter()
                .min_by(|a, b| a.score.total_cmp(&b.score).then(a.key.cmp(&b.key)));
            let Some(victim) = victim else { break };
            if victim.key == fresh {
                self.stats.rejected_after_build += 1;
            }
            self.evict(victim.key);
        }
    }

    /// The caller could not build the payloads of an admitted candidate.
    pub fn abort(&mut self, candidate: Candidate) {
        drop(candidate);
        self.release_orphans();
    }

    pub(in super::super) fn release_orphans(&mut self) {
        for h in std::mem::take(&mut self.orphans) {
            if self.blocks.get(&h).is_some_and(|b| b.refs == 0) {
                if let Some(block) = self.blocks.remove(&h) {
                    self.block_bytes -= block.bytes;
                }
            }
        }
    }

    /// Remove a node and every block only it covered.
    pub(in super::super) fn evict(&mut self, key: u64) {
        self.evict_keeping(key, &HashSet::new());
    }

    /// The store holds one more node of `session`, current as of this request.
    pub(in super::super) fn hold_session(&mut self, session: u64) {
        let entry = self.sessions.entry(session).or_insert(SessionUse { seen_at: self.clock, nodes: 0 });
        entry.nodes += 1;
    }

    /// The node is gone: its session has one node less. The entry stays: a session that lost its last state to the
    /// budget is still in the rotation if it keeps asking, and the live window counts the sessions the store has seen
    /// (see [`Self::forget_stale_sessions`]), not only the ones it still holds state for.
    fn session_released(&mut self, node: &Node<N, B>) {
        if let Some(entry) = self.sessions.get_mut(&node.session) {
            entry.nodes = entry.nodes.saturating_sub(1);
        }
    }

    /// One sweep per request: a session that holds no state any more and has not been seen for a whole window has
    /// left the rotation and stops counting towards it. A session that still holds a node is never dropped here.
    pub(in super::super) fn forget_stale_sessions(&mut self) {
        let window = self.sessions.len() as u64;
        let clock = self.clock;
        self.sessions.retain(|_, used| used.nodes > 0 || clock.saturating_sub(used.seen_at) <= window);
    }

    /// Take the tail node `key` out of the list of its parent block.
    fn unlink_tail(&mut self, node: &Node<N, B>, key: u64) {
        let Some(parent) = node.path.last() else { return };
        let Some(list) = self.tails.get_mut(parent) else { return };
        list.retain(|k| *k != key);
        if list.is_empty() {
            self.tails.remove(parent);
        }
    }

    /// The node gives up its reference on block `h`; the block goes with the last one, unless it is in `keep` (then
    /// it stays as an orphan).
    fn release_block(&mut self, h: u64, keep: &HashSet<u64>) {
        let gone = match self.blocks.get_mut(&h) {
            Some(block) => {
                block.refs -= 1;
                block.refs == 0
            }
            None => false,
        };
        if gone && keep.contains(&h) {
            self.orphans.insert(h);
        } else if gone && let Some(block) = self.blocks.remove(&h) {
            self.block_bytes -= block.bytes;
        }
    }

    /// `evict`, except that blocks in `keep` stay (as orphans) when this was their last node.
    pub(in super::super) fn evict_keeping(&mut self, key: u64, keep: &HashSet<u64>) {
        let Some(node) = self.nodes.remove(&key) else {
            return;
        };
        self.node_bytes -= node.bytes;
        self.stats.evicted += 1;
        self.session_released(&node);
        if node.tail.is_some() {
            self.unlink_tail(&node, key);
        }
        for h in node.path.iter() {
            self.release_block(*h, keep);
        }
    }

    /// Drop everything (the device state the payloads were taken from is gone or suspect).
    pub fn clear(&mut self) {
        self.orphans.clear();
        self.blocks.clear();
        self.nodes.clear();
        self.tails.clear();
        self.sessions.clear();
        self.node_bytes = 0;
        self.block_bytes = 0;
    }

    /// Change the budget (e.g. the operator or the memory guard); evicts down to it. There is no candidate to earn
    /// the room here, so the eviction still discounts only the sessions outside the live window: a squeeze takes a
    /// stopped session's states before a running session's newest one.
    pub fn set_budget(&mut self, bytes: usize) {
        self.cfg.budget_bytes = bytes;
        let floor = self.live_floor();
        self.enforce_budget(0, floor);
    }

    #[cfg(any(test, feature = "testing"))]
    pub fn check_invariants(&self) {
        let mut refs: HashMap<u64, u32> = HashMap::new();
        let mut held: HashMap<u64, u32> = HashMap::new();
        let mut node_bytes = 0;
        for node in self.nodes.values() {
            node_bytes += node.bytes;
            assert!(self.sessions.contains_key(&node.session), "a node's session has no entry");
            *held.entry(node.session).or_default() += 1;
            for h in node.path.iter() {
                assert!(self.blocks.contains_key(h), "a node's block is missing");
                *refs.entry(*h).or_default() += 1;
            }
        }
        for (session, used) in &self.sessions {
            assert_eq!(held.get(session).copied().unwrap_or(0), used.nodes, "the node count of a session");
        }
        let mut block_bytes = 0;
        for (h, b) in &self.blocks {
            assert_eq!(refs.get(h).copied().unwrap_or(0), b.refs, "refcount of a block");
            assert!(b.refs > 0 || self.orphans.contains(h), "an unreferenced block is kept");
            block_bytes += b.bytes;
        }
        assert_eq!((node_bytes, block_bytes), (self.node_bytes, self.block_bytes));
    }
}
