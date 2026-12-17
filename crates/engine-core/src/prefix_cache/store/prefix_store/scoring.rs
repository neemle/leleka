//! The value of every node of the store: the tokens an eviction would cost per byte it frees.

use super::{ByteSize, HashMap, HashSet, Node, PrefixStore, Scored};

impl<N: ByteSize, B: ByteSize> PrefixStore<N, B> {
    /// How many of the `removed` nodes cover each block.
    fn cover_counts(&self, removed: &HashSet<u64>) -> HashMap<u64, u32> {
        let mut cover: HashMap<u64, u32> = HashMap::new();
        for key in removed {
            if let Some(node) = self.nodes.get(key) {
                for h in node.path.iter() {
                    *cover.entry(*h).or_default() += 1;
                }
            }
        }
        cover
    }

    /// The nearest ancestor of `node` that is a node still standing: (blocks from the start through it, its key).
    /// A tail node's nearest ancestor may be the grid node at the end of its own path.
    fn nearest_surviving(&self, node: &Node<N, B>, removed: &HashSet<u64>) -> Option<(usize, u64)> {
        let upto = if node.tail.is_some() { node.path.len() } else { node.path.len() - 1 };
        (0..upto).rev().find_map(|i| {
            let h = node.path[i];
            (self.nodes.contains_key(&h) && !removed.contains(&h)).then_some((i + 1, h))
        })
    }

    /// For every node not removed: the tokens up to its nearest surviving ancestor, and the number of surviving
    /// children of every node.
    fn surviving_ancestors(&self, removed: &HashSet<u64>) -> (HashMap<u64, usize>, HashMap<u64, u32>) {
        let g = self.cfg.block_tokens;
        let mut ancestor: HashMap<u64, usize> = HashMap::with_capacity(self.nodes.len());
        let mut children: HashMap<u64, u32> = HashMap::new();
        for (key, node) in &self.nodes {
            if removed.contains(key) {
                continue;
            }
            let mut depth = 0;
            if let Some((blocks, parent)) = self.nearest_surviving(node, removed) {
                depth = blocks * g;
                *children.entry(parent).or_default() += 1;
            }
            ancestor.insert(*key, depth);
        }
        (ancestor, children)
    }

    /// The bytes evicting `node` frees: its own, and those of every block no other surviving node covers (blocks in
    /// `protect` stay whatever happens).
    fn freed_by(&self, node: &Node<N, B>, cover: &HashMap<u64, u32>, protect: &HashSet<u64>) -> usize {
        let mut freed = node.bytes;
        for h in node.path.iter() {
            let block = &self.blocks[h];
            if block.refs.saturating_sub(cover.get(h).copied().unwrap_or(0)) == 1 && !protect.contains(h) {
                freed += block.bytes;
            }
        }
        freed
    }

    /// Whether the session that owns the node has been idle longer than the requesting session had been when it sent
    /// this request: nobody is coming back to this state, so it saves nothing and has to give way first.
    fn idle_session(&self, session: u64, floor: u64) -> bool {
        self.sessions.get(&session).is_some_and(|used| used.seen_at < floor)
    }

    /// Value of every node not in `removed`: expected tokens saved per byte its eviction frees. A node's saving is
    /// measured against its nearest SURVIVING ancestor, so thinning a chain makes what is left worth more.
    /// `protect`: blocks that stay whatever happens (the path of an entry being admitted).
    /// `floor`: a node of a session idle before this clock is worth nothing (see [`Self::idle_session`]).
    pub(in super::super) fn scores(
        &self,
        removed: &HashSet<u64>,
        protect: &HashSet<u64>,
        floor: u64,
    ) -> Vec<Scored> {
        let cover = self.cover_counts(removed);
        let (ancestor, children) = self.surviving_ancestors(removed);
        let mut out = Vec::with_capacity(ancestor.len());
        for (key, node) in &self.nodes {
            let Some(&anc) = ancestor.get(key) else {
                continue;
            };
            let freed = self.freed_by(node, &cover, protect);
            let marginal = (self.tokens_of(node) - anc) as f64;
            let p =
                if self.idle_session(node.session, floor) {
                    0.0
                } else {
                    self.probability(node, children.get(key).copied().unwrap_or(0))
                };
            out.push(Scored { key: *key, score: p * marginal / freed.max(1) as f64, value: p * marginal, freed });
        }
        out
    }
}
