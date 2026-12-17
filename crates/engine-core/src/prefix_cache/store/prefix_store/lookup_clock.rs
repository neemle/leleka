//! Construction, statistics, request clock and expiry of the prefix store, and its lookups: the longest token-exact
//! match, the hash-only prefix match a router uses, the node heads, and the hit and miss records that feed admission.

use super::{
    ByteSize, CHAIN_SEED, HashMap, HashSet, Match, Node, PrefixStore, Stats, StoreConfig, chain_step, decayed,
};

impl<N: ByteSize, B: ByteSize> PrefixStore<N, B> {
    pub fn new(cfg: StoreConfig) -> Self {
        assert!(
            cfg.block_tokens > 0 && cfg.block_tokens % 4 == 0,
            "block_tokens must be a positive multiple of the 4-cell page"
        );
        Self {
            cfg,
            blocks: HashMap::new(),
            nodes: HashMap::new(),
            tails: HashMap::new(),
            sessions: HashMap::new(),
            next_session: 0,
            clock: 0,
            now_ms: 0,
            node_bytes: 0,
            block_bytes: 0,
            stats: Stats::default(),
            orphans: HashSet::new(),
        }
    }
    pub fn config(&self) -> &StoreConfig {
        &self.cfg
    }
    pub fn stats(&self) -> &Stats {
        &self.stats
    }
    pub fn bytes(&self) -> usize {
        self.node_bytes + self.block_bytes
    }
    pub fn node_bytes(&self) -> usize {
        self.node_bytes
    }
    pub fn block_bytes(&self) -> usize {
        self.block_bytes
    }
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }
    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }
    pub fn clock(&self) -> u64 {
        self.clock
    }

    /// A new request begins: ages every prior and hit mass by one tick.
    pub fn tick(&mut self, prompt_tokens: usize) {
        self.clock += 1;
        self.stats.requests += 1;
        self.stats.prompt_tokens += prompt_tokens as u64;
    }

    /// `tick` with the wall time of the request, in milliseconds on any monotonic scale.
    pub fn tick_at(&mut self, prompt_tokens: usize, now_ms: u64) {
        self.now_ms = self.now_ms.max(now_ms);
        self.tick(prompt_tokens);
    }

    /// Advance the wall time without a request (the idle sweep).
    pub fn set_now(&mut self, now_ms: u64) {
        self.now_ms = self.now_ms.max(now_ms);
    }

    /// Drop every node unused for longer than the retention time; returns how many went (their blocks with them).
    pub fn expire(&mut self) -> usize {
        let limit = self.cfg.policy.retention_ms;
        if limit == 0 {
            return 0;
        }
        let now = self.now_ms;
        let stale: Vec<u64> = self
            .nodes
            .iter()
            .filter(|(_, node)| now.saturating_sub(node.last_used_ms) > limit)
            .map(|(key, _)| *key)
            .collect();
        for key in &stale {
            self.evict(*key);
        }
        self.stats.expired += stale.len() as u64;
        stale.len()
    }

    /// How much of its value a node keeps at its age: 1 when just used, `recency_floor` at the retention limit.
    pub(in super::super) fn recency(&self, node: &Node<N, B>) -> f64 {
        let p = &self.cfg.policy;
        if p.retention_ms == 0 {
            return 1.0;
        }
        let age = self.now_ms.saturating_sub(node.last_used_ms) as f64 / p.retention_ms as f64;
        1.0 - (1.0 - p.recency_floor) * age.min(1.0)
    }

    pub fn contains_node(&self, key: u64) -> bool {
        self.nodes.contains_key(&key)
    }
    pub fn node_payload(&self, key: u64) -> Option<&N> {
        self.nodes.get(&key).map(|n| &n.payload)
    }
    /// Tokens the node covers.
    pub fn node_tokens(&self, key: u64) -> Option<usize> {
        self.nodes.get(&key).map(|n| self.tokens_of(n))
    }
    pub(in super::super) fn tokens_of(&self, node: &Node<N, B>) -> usize {
        node.path.len() * self.cfg.block_tokens + node.tail.as_ref().map_or(0, |t| t.tokens.len())
    }
    /// The tail of a request-end node: its cells, where they start and how many tokens they cover.
    pub fn tail_of(&self, key: u64) -> Option<(&B, usize, usize)> {
        let node = self.nodes.get(&key)?;
        let tail = node.tail.as_ref()?;
        Some((&tail.payload, node.path.len() * self.cfg.block_tokens, tail.tokens.len()))
    }
    /// The payloads of the node's blocks from block `from_block` on, with their block indices.
    pub fn blocks_from(&self, key: u64, from_block: usize) -> Option<Vec<(usize, &B)>> {
        let node = self.nodes.get(&key)?;
        let mut out = Vec::with_capacity(node.path.len().saturating_sub(from_block));
        for (j, h) in node.path.iter().enumerate().skip(from_block) {
            out.push((j, &self.blocks.get(h)?.payload));
        }
        Some(out)
    }

    /// The deepest request-end checkpoint that extends the block `h` (ending at token `end`) and whose tokens are the
    /// prompt's next ones, within `limit`; `best` when none reaches further.
    fn best_tail(
        &self,
        h: u64,
        (end, limit): (usize, usize),
        tokens: &[i32],
        mut best: Option<Match>,
    ) -> Option<Match> {
        for key in self.tails.get(&h).into_iter().flatten() {
            let Some(tail) = self.nodes.get(key).and_then(|n| n.tail.as_ref()) else {
                continue;
            };
            let upto = end + tail.tokens.len();
            if upto <= limit
                && best.is_none_or(|b| upto > b.tokens)
                && tokens.get(end..upto).is_some_and(|t| t == &*tail.tokens)
            {
                best = Some(Match { key: *key, tokens: upto });
            }
        }
        best
    }

    /// The deepest node that is a prefix of `tokens` and covers at most `limit` tokens. The blocks are compared
    /// token for token, so a hash collision cannot produce a hit.
    pub fn longest_match(&self, tokens: &[i32], limit: usize) -> Option<Match> {
        let g = self.cfg.block_tokens;
        let mut prev = CHAIN_SEED;
        let mut best = None;
        for (j, block) in tokens.chunks_exact(g).enumerate() {
            let end = (j + 1) * g;
            if end > limit {
                break;
            }
            let h = chain_step(prev, block);
            if !self.blocks.get(&h).is_some_and(|b| *b.tokens == *block) {
                break;
            }
            prev = h;
            if self.nodes.contains_key(&h) {
                best = Some(Match { key: h, tokens: end });
            }
            best = self.best_tail(h, (end, limit), tokens, best);
        }
        best
    }

    /// The deepest node among `chain` (chain values of a prompt's blocks, from [`super::hash::chain`]): the tokens
    /// of a cached prefix of that prompt, 0 when none. Hash-only (the router's query): it cannot see collisions.
    pub fn prefix_match(&self, chain: &[u64]) -> usize {
        chain.iter().rposition(|h| self.nodes.contains_key(h)).map_or(0, |j| (j + 1) * self.cfg.block_tokens)
    }

    /// Every node as `(key, tokens)`, deepest first.
    pub fn heads(&self) -> Vec<(u64, usize)> {
        let mut heads: Vec<(u64, usize)> = self
            .nodes
            .iter()
            .filter(|(_, n)| n.tail.is_none())
            .map(|(k, n)| (*k, n.path.len() * self.cfg.block_tokens))
            .collect();
        heads.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        heads
    }

    /// The heads ranked by value (best first), for a summary that has to leave some out.
    pub fn heads_by_value(&self) -> Vec<(u64, usize)> {
        let mut scored = self.scores(&HashSet::new(), &HashSet::new(), 0);
        scored.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.key.cmp(&b.key)));
        scored
            .iter()
            .filter(|s| self.nodes[&s.key].tail.is_none())
            .map(|s| (s.key, self.nodes[&s.key].path.len() * self.cfg.block_tokens))
            .collect()
    }

    /// A request used one of the session's nodes: it is current again, and the clock it was last seen at becomes the
    /// yardstick its own candidates judge their victims against.
    pub(in super::super) fn use_session(&mut self, session: u64) {
        if let Some(used) = self.sessions.get_mut(&session)
            && used.seen_at != self.clock
        {
            used.last_seen = used.seen_at;
            used.seen_at = self.clock;
        }
    }

    pub fn record_miss(&mut self) {
        self.stats.misses += 1;
    }

    /// Whether the node has descendants, i.e. whether histories fork below it: a system prompt shared by several
    /// sessions, or a rewritten history. (A session's own frontier has none.)
    pub fn is_branch_point(&self, key: u64) -> bool {
        let Some(node) = self.nodes.get(&key) else {
            return false;
        };
        if node.tail.is_some() {
            return false;
        }
        let at = node.path.len() - 1;
        self.nodes.values().any(|other| other.path.len() > node.path.len() && other.path[at] == key)
    }

    /// A request resumed from `m`. A hit on a branch point counts as evidence of sharing, a hit on a frontier as
    /// the session's own continuation (see [`PolicyParams`]).
    pub fn record_hit(&mut self, m: &Match) {
        let branch = self.is_branch_point(m.key);
        self.record_hit_as(m, branch);
    }

    /// `record_hit` with the sharing verdict given by the caller.
    pub fn record_hit_as(&mut self, m: &Match, shared: bool) {
        let weight = if shared { self.cfg.policy.shared_weight } else { self.cfg.policy.continuation_weight };
        let clock = self.clock;
        let half_life = self.cfg.policy.half_life;
        let session = self.nodes.get(&m.key).map(|node| node.session);
        if let Some(node) = self.nodes.get_mut(&m.key) {
            node.hit_mass = decayed(node.hit_mass, clock - node.hit_stamp, half_life) + weight;
            node.hit_stamp = clock;
            node.touched = clock;
            node.last_used_ms = self.now_ms;
            node.hits += 1;
            node.shared_hits += u64::from(shared);
            self.stats.hits += 1;
            self.stats.shared_hits += u64::from(shared);
            self.stats.reused_tokens += m.tokens as u64;
        }
        if let Some(session) = session {
            self.use_session(session);
        }
    }

    pub(in super::super) fn probability(&self, node: &Node<N, B>, children: u32) -> f64 {
        let p = &self.cfg.policy;
        let prior = if children == 0 && node.frontier {
            p.frontier_prior
        } else {
            1.0 - (1.0 - p.interior_prior).powi(1 + children as i32)
        };
        let base = prior * decayed(1.0, self.clock - node.touched, p.half_life);
        let mass = decayed(node.hit_mass, self.clock - node.hit_stamp, p.half_life);
        (1.0 - (1.0 - base) * (-p.hit_gain * mass).exp()) * self.recency(node)
    }
}
