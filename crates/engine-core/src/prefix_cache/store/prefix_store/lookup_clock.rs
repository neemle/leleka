//! Construction, statistics, request clock and expiry of the prefix store, and its lookups: the longest token-exact
//! match, the hash-only prefix match a router uses, the node heads, and the hit and miss records that feed admission.

use super::{ByteSize, HashMap, HashSet, Match, Node, PrefixStore, Stats, StoreConfig, chain, decayed};

/// Turns of slack the live window carries on top of the rotation it estimates (see [`PrefixStore::live_floor`]).
const SLACK_TURNS: u64 = 2;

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

    /// A new request begins: ages every prior and hit mass by one tick, and drops the sessions that have left the
    /// rotation.
    pub fn tick(&mut self, prompt_tokens: usize) {
        self.clock += 1;
        self.forget_stale_sessions();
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

    /// The deepest node that is a prefix of `tokens` and covers at most `limit` tokens.
    pub fn longest_match(&self, tokens: &[i32], limit: usize) -> Option<Match> {
        self.deepest_match(&chain(tokens, self.cfg.block_tokens), tokens, limit)
    }

    /// THE resume-node selector, called by the lookup and by the admission path so they cannot pick different nodes:
    /// the deepest node that is a token prefix of `tokens` and covers at most `limit` of them, walked over `path` (the
    /// chain values of `tokens`' full blocks). The walk stops at the first block the store does not hold token for
    /// token, so a hash collision cannot produce a hit, and where several request-end nodes of one block match the
    /// same prompt the DEEPEST of them wins, never the first one inserted.
    pub(in super::super) fn deepest_match(&self, path: &[u64], tokens: &[i32], limit: usize) -> Option<Match> {
        let g = self.cfg.block_tokens;
        let mut best: Option<Match> = None;
        for (j, h) in path.iter().enumerate() {
            let end = (j + 1) * g;
            if end > limit || !self.blocks.get(h).is_some_and(|b| *b.tokens == tokens[j * g..end]) {
                break;
            }
            if self.nodes.contains_key(h) {
                best = Some(Match { key: *h, tokens: end });
            }
            best = self.best_tail(*h, (end, limit), tokens, best);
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

    /// The heads ranked by value (best first), for a summary that has to leave some out. It ranks what the store
    /// holds and decides nothing, so it discounts no session (floor 0) rather than using [`Self::live_floor`].
    pub fn heads_by_value(&self) -> Vec<(u64, usize)> {
        let mut scored = self.scores(&HashSet::new(), &HashSet::new(), 0);
        scored.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.key.cmp(&b.key)));
        scored
            .iter()
            .filter(|s| self.nodes[&s.key].tail.is_none())
            .map(|s| (s.key, self.nodes[&s.key].path.len() * self.cfg.block_tokens))
            .collect()
    }

    /// The clock a session had to be used at to still count as live: a victim whose session was last used before this
    /// belongs to a session that has stopped taking turns, and its state saves nothing for anybody asking for room.
    ///
    /// THE rule: the store has seen `S` sessions - every one that holds a node, plus the ones whose states the budget
    /// has already taken from it, since such a session is still asking and a window that forgot it would call every
    /// session too small to keep its state stopped and turn the store into a churn - so a session used within the last
    /// `S + SLACK_TURNS` requests is still in that rotation, while one that has missed the whole rotation and the slack
    /// has been passed over by every session the store knows about and counts as stopped; the floor is that clock. The
    /// window is a property of the store and not of the requester, so a session that asks less often than the one now
    /// admitting stays live as long as its own gap stays inside it, and a session with no history of its own - one
    /// resuming from a shared branch point - is measured exactly as one with a long history, which is what lets a
    /// session starting at the branch point take room from a session that stopped. `S` only grows with new sessions, so
    /// a burst of them widens the window instead of narrowing it and can take room only from sessions already out of
    /// the rotation, never from every live session at once. The slack is there because `S` estimates the rotation and
    /// can lag: entries are pruned as sessions fall out, and a session's clock is stamped when it is admitted rather
    /// than when it asks. What the rule costs is that `S` also counts sessions that stopped asking while still holding
    /// state, so a store crowded with those is slow to call a session stopped, and the retention clock
    /// (`retention_ms`) is what clears them.
    pub(in super::super) fn live_floor(&self) -> u64 {
        self.clock.saturating_sub(self.sessions.len() as u64 + SLACK_TURNS)
    }

    /// A request used one of the session's nodes: it is in the rotation again as of this request.
    pub(in super::super) fn use_session(&mut self, session: u64) {
        if let Some(used) = self.sessions.get_mut(&session) {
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
