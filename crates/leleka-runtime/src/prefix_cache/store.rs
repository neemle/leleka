//! The content-addressed prefix store: shared blocks, checkpoint nodes, and the adaptive admission and eviction
//! policy (`docs/prefix-cache.md`, "Design").
//!
//! * A **block** holds the K/V cells and index rows of `block_tokens` consecutive tokens, keyed by the hash chain
//!   value after it (so by the whole token prefix it ends). Two sessions with the same system prompt reach the same
//!   blocks and share ONE copy; a block is freed when no node covers it any more (`refs`).
//! * A **node** is a checkpoint: the model's recurrent state after a whole number of blocks `k`, keyed by the chain
//!   value after block `k - 1`. Restoring it needs its `k` blocks and nothing else, so a request resumes from the
//!   deepest node that is a prefix of its prompt, whichever session created it.
//! * Admission and eviction work on expected tokens saved per byte (see [`PolicyParams`]); the store never holds
//!   more than `budget_bytes` of payload.
//!
//! The payload types are the caller's (host images in production, tiny structs in the tests); the store only needs
//! their sizes.

use super::hash::{chain_step, CHAIN_SEED};
use std::collections::{HashMap, HashSet};

/// Bytes a payload pins in host memory.
pub trait ByteSize {
    fn byte_size(&self) -> usize;
}

/// Knobs of the value estimate. The defaults are the operator-facing policy; `docs/prefix-cache.md` explains them.
#[derive(Clone, Debug, PartialEq)]
pub struct PolicyParams {
    /// Probability that the next request of a session continues from the deepest node it just created.
    pub frontier_prior: f64,
    /// Probability that an interior node (one with a deeper neighbour in its chain) is hit again; each branch below
    /// it raises it, because a branch point is by definition shared.
    pub interior_prior: f64,
    /// Weight of the decayed hit mass in the hit probability.
    pub hit_gain: f64,
    /// Hit mass of a hit by ANOTHER session than the one that built the node (a shared root, or a rewrite of
    /// history): evidence that the node is a branch point.
    pub shared_weight: f64,
    /// Hit mass of a session's own continuation. 0 by default: such a hit only says the node WAS the session's
    /// frontier, which the frontier prior already values, and counting it would keep every superseded frontier
    /// looking like a branch point. (It still refreshes the node's age.)
    pub continuation_weight: f64,
    /// Requests after which priors and hit mass halve.
    pub half_life: f64,
    /// Session retention in milliseconds of wall time: a node nobody has used for this long is dropped (`expire`), and
    /// until then the older a node's last use, the lower it ranks against newer sessions when the budget runs out
    /// (`recency_floor` at the limit). 0 = no time limit. Default 60 minutes.
    pub retention_ms: u64,
    /// Share of a node's value that survives at the end of the retention window (1.0 = age never matters).
    pub recency_floor: f64,
}
impl Default for PolicyParams {
    fn default() -> Self {
        Self {
            frontier_prior: 0.5,
            interior_prior: 0.03,
            hit_gain: 1.0,
            shared_weight: 3.0,
            continuation_weight: 0.0,
            half_life: 256.0,
            retention_ms: 60 * 60 * 1000,
            recency_floor: 0.1,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct StoreConfig {
    /// Tokens per block; every node sits on a multiple of it.
    pub block_tokens: usize,
    /// Payload bytes the store may hold.
    pub budget_bytes: usize,
    /// Hard cap on checkpoint nodes (each also bounds an O(nodes x depth) scoring pass).
    pub max_nodes: usize,
    pub policy: PolicyParams,
}

/// Counters for the metrics line and the status endpoint.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub requests: u64,
    pub hits: u64,
    /// Hits on a branch point: a node with descendants (a prefix shared by several sessions, or a forked history).
    pub shared_hits: u64,
    pub misses: u64,
    pub reused_tokens: u64,
    pub prompt_tokens: u64,
    pub admitted: u64,
    pub already_cached: u64,
    pub rejected: u64,
    pub evicted: u64,
    /// Nodes dropped because no request used them for the retention time (also counted in `evicted`).
    pub expired: u64,
    /// Admitted on an estimate, then evicted at once because the real payload was bigger and worth less.
    pub rejected_after_build: u64,
}

struct Block<B> {
    tokens: Box<[i32]>,
    payload: B,
    bytes: usize,
    /// Nodes whose path covers this block.
    refs: u32,
}

/// The part of a request-end checkpoint that is not a whole block: the tokens after the last full block of its path and
/// their cells (rounded up to whole 4-cell pages by the device side).
struct Tail<B> {
    tokens: Box<[i32]>,
    payload: B,
}

struct Node<N, B> {
    /// Chain values of blocks `0..k`. For a grid node the last one is the node's key; a TAIL node (a checkpoint at the end of a
    /// request, between two grid points) has the key `chain_step(path[k - 1], tail tokens)` and covers `k` blocks plus its tail.
    path: Box<[u64]>,
    tail: Option<Tail<B>>,
    payload: N,
    bytes: usize,
    touched: u64,
    /// Wall time (the store's `now_ms`) of the last request that used this node, or of its creation.
    last_used_ms: u64,
    hit_mass: f64,
    hit_stamp: u64,
    hits: u64,
    shared_hits: u64,
    /// Built as the deepest node of its request (the likeliest resume point of the session's next request).
    frontier: bool,
}

/// The deepest cached node that is a prefix of a prompt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Match {
    pub key: u64,
    pub tokens: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reject {
    /// The entry alone is bigger than the budget.
    TooLarge,
    /// Making room would evict entries worth more than this one.
    NotWorth,
    /// Nothing left to evict.
    NoRoom,
    /// A block with this chain value holds other tokens (a 64-bit collision): never cached.
    Collision,
    /// `commit` got blocks other than the candidate's missing ones.
    Mismatch,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Consider {
    /// A node for exactly this prefix exists (it was touched).
    Exists,
    Rejected(Reject),
    /// Room was made; build the payloads and `commit`.
    Admit(Candidate),
}

/// An admitted insertion waiting for its payloads.
#[derive(Debug, PartialEq, Eq)]
pub struct Candidate {
    key: u64,
    path: Vec<u64>,
    /// Tokens after the last full block (0 for a grid node).
    tail_len: usize,
    /// Block indices (0-based) whose payload the store does not hold yet.
    pub missing: Vec<usize>,
    frontier: bool,
}
impl Candidate {
    pub fn key(&self) -> u64 {
        self.key
    }
    /// Blocks the node covers.
    pub fn blocks(&self) -> usize {
        self.path.len()
    }
}

struct Scored {
    key: u64,
    /// Expected tokens saved per byte freed (the order victims are taken in).
    score: f64,
    /// Expected tokens saved (probability of a hit x tokens only this node saves).
    value: f64,
    freed: usize,
}

pub struct PrefixStore<N, B> {
    cfg: StoreConfig,
    blocks: HashMap<u64, Block<B>>,
    nodes: HashMap<u64, Node<N, B>>,
    /// Tail nodes by the chain value of the last full block they extend.
    tails: HashMap<u64, Vec<u64>>,
    clock: u64,
    /// Wall time in milliseconds as of the last `tick_at` / `set_now`; supplied by the caller so the policy is deterministic.
    now_ms: u64,
    node_bytes: usize,
    block_bytes: usize,
    stats: Stats,
    /// Blocks of an admitted candidate's path whose last node was evicted to make room for it: kept (the candidate
    /// is about to cover them again) until `commit` or `abort`.
    orphans: HashSet<u64>,
}

impl<N: ByteSize, B: ByteSize> PrefixStore<N, B> {
    pub fn new(cfg: StoreConfig) -> Self {
        assert!(cfg.block_tokens > 0 && cfg.block_tokens % 4 == 0, "block_tokens must be a positive multiple of the 4-cell page");
        Self { cfg, blocks: HashMap::new(), nodes: HashMap::new(), tails: HashMap::new(), clock: 0, now_ms: 0, node_bytes: 0, block_bytes: 0, stats: Stats::default(), orphans: HashSet::new() }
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
        let stale: Vec<u64> = self.nodes.iter().filter(|(_, node)| now.saturating_sub(node.last_used_ms) > limit).map(|(key, _)| *key).collect();
        for key in &stale {
            self.evict(*key);
        }
        self.stats.expired += stale.len() as u64;
        stale.len()
    }

    /// How much of its value a node keeps at its age: 1 when just used, `recency_floor` at the retention limit.
    fn recency(&self, node: &Node<N, B>) -> f64 {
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
    fn tokens_of(&self, node: &Node<N, B>) -> usize {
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
            match self.blocks.get(&h) {
                Some(b) if *b.tokens == *block => {}
                _ => break,
            }
            prev = h;
            if self.nodes.contains_key(&h) {
                best = Some(Match { key: h, tokens: end });
            }
            // request-end checkpoints that extend this block (the longest whose tokens are the prompt's next ones)
            if let Some(keys) = self.tails.get(&h) {
                for key in keys {
                    let Some(tail) = self.nodes.get(key).and_then(|n| n.tail.as_ref()) else { continue };
                    let upto = end + tail.tokens.len();
                    if upto <= limit && best.is_none_or(|b| upto > b.tokens) && tokens.get(end..upto).is_some_and(|t| t == &*tail.tokens) {
                        best = Some(Match { key: *key, tokens: upto });
                    }
                }
            }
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
        let mut heads: Vec<(u64, usize)> =
            self.nodes.iter().filter(|(_, n)| n.tail.is_none()).map(|(k, n)| (*k, n.path.len() * self.cfg.block_tokens)).collect();
        heads.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        heads
    }

    /// The heads ranked by value (best first), for a summary that has to leave some out.
    pub fn heads_by_value(&self) -> Vec<(u64, usize)> {
        let mut scored = self.scores(&HashSet::new(), &HashSet::new());
        scored.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.key.cmp(&b.key)));
        scored
            .iter()
            .filter(|s| self.nodes[&s.key].tail.is_none())
            .map(|s| (s.key, self.nodes[&s.key].path.len() * self.cfg.block_tokens))
            .collect()
    }

    pub fn record_miss(&mut self) {
        self.stats.misses += 1;
    }

    /// Whether the node has descendants, i.e. whether histories fork below it: a system prompt shared by several
    /// sessions, or a rewritten history. (A session's own frontier has none.)
    pub fn is_branch_point(&self, key: u64) -> bool {
        let Some(node) = self.nodes.get(&key) else { return false };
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
    }

    fn probability(&self, node: &Node<N, B>, children: u32) -> f64 {
        let p = &self.cfg.policy;
        let prior = if children == 0 && node.frontier { p.frontier_prior } else { 1.0 - (1.0 - p.interior_prior).powi(1 + children as i32) };
        let base = prior * decayed(1.0, self.clock - node.touched, p.half_life);
        let mass = decayed(node.hit_mass, self.clock - node.hit_stamp, p.half_life);
        (1.0 - (1.0 - base) * (-p.hit_gain * mass).exp()) * self.recency(node)
    }

    /// Value of every node not in `removed`: expected tokens saved per byte its eviction frees. A node's saving is
    /// measured against its nearest SURVIVING ancestor, so thinning a chain makes what is left worth more.
    /// `protect`: blocks that stay whatever happens (the path of an entry being admitted).
    fn scores(&self, removed: &HashSet<u64>, protect: &HashSet<u64>) -> Vec<Scored> {
        let g = self.cfg.block_tokens;
        let mut cover: HashMap<u64, u32> = HashMap::new();
        for key in removed {
            if let Some(node) = self.nodes.get(key) {
                for h in node.path.iter() {
                    *cover.entry(*h).or_default() += 1;
                }
            }
        }
        let mut ancestor: HashMap<u64, usize> = HashMap::with_capacity(self.nodes.len());
        let mut children: HashMap<u64, u32> = HashMap::new();
        for (key, node) in &self.nodes {
            if removed.contains(key) {
                continue;
            }
            let mut depth = 0;
            // a tail node's nearest ancestor may be the grid node at the end of its own path
            let upto = if node.tail.is_some() { node.path.len() } else { node.path.len() - 1 };
            for i in (0..upto).rev() {
                let h = node.path[i];
                if self.nodes.contains_key(&h) && !removed.contains(&h) {
                    depth = (i + 1) * g;
                    *children.entry(h).or_default() += 1;
                    break;
                }
            }
            ancestor.insert(*key, depth);
        }
        let mut out = Vec::with_capacity(ancestor.len());
        for (key, node) in &self.nodes {
            let Some(&anc) = ancestor.get(key) else { continue };
            let mut freed = node.bytes;
            for h in node.path.iter() {
                let block = &self.blocks[h];
                if block.refs.saturating_sub(cover.get(h).copied().unwrap_or(0)) == 1 && !protect.contains(h) {
                    freed += block.bytes;
                }
            }
            let marginal = (self.tokens_of(node) - anc) as f64;
            let p = self.probability(node, children.get(key).copied().unwrap_or(0));
            out.push(Scored { key: *key, score: p * marginal / freed.max(1) as f64, value: p * marginal, freed });
        }
        out
    }

    /// Decide whether a node for `tokens` (a whole number of blocks) is worth its bytes, making room if so.
    /// `est_state` / `est_block`: the sizes the payloads are expected to have. Evictions made here are final even if
    /// the caller then fails to build the payloads.
    pub fn consider(&mut self, tokens: &[i32], frontier: bool, est_state: usize, est_block: usize) -> Consider {
        let g = self.cfg.block_tokens;
        assert!(!tokens.is_empty() && tokens.len() % g == 0, "a node covers whole blocks");
        self.consider_at(tokens, frontier, est_state, est_block)
    }

    /// `consider` for a checkpoint at the END OF A REQUEST: `tokens` is a whole number of blocks (at least one) plus a tail of
    /// 1..block_tokens tokens. The tail's cells are charged as the same share of a block.
    pub fn consider_tail(&mut self, tokens: &[i32], frontier: bool, est_state: usize, est_block: usize) -> Consider {
        let g = self.cfg.block_tokens;
        assert!(tokens.len() > g && tokens.len() % g != 0, "a tail node extends at least one whole block by a partial one");
        self.consider_at(tokens, frontier, est_state, est_block)
    }

    fn consider_at(&mut self, tokens: &[i32], frontier: bool, est_state: usize, est_block: usize) -> Consider {
        let g = self.cfg.block_tokens;
        let tail_len = tokens.len() % g;
        self.release_orphans();
        let mut path = Vec::with_capacity(tokens.len() / g);
        let mut missing = Vec::new();
        let mut prev = CHAIN_SEED;
        for (j, block) in tokens.chunks_exact(g).enumerate() {
            let h = chain_step(prev, block);
            match self.blocks.get(&h) {
                Some(b) if *b.tokens != *block => {
                    self.stats.rejected += 1;
                    return Consider::Rejected(Reject::Collision);
                }
                Some(_) => {}
                None => missing.push(j),
            }
            path.push(h);
            prev = h;
        }
        let key = if tail_len == 0 { prev } else { chain_step(prev, &tokens[tokens.len() - tail_len..]) };
        if let Some(node) = self.nodes.get_mut(&key) {
            node.touched = self.clock;
            node.last_used_ms = self.now_ms;
            self.stats.already_cached += 1;
            return Consider::Exists;
        }
        let need = est_state + missing.len() * est_block + (est_block as u128 * tail_len as u128 / g as u128) as usize;
        if need > self.cfg.budget_bytes {
            self.stats.rejected += 1;
            return Consider::Rejected(Reject::TooLarge);
        }
        let protect: HashSet<u64> = path.iter().copied().collect();
        let mut removed: Vec<u64> = Vec::new();
        let mut removed_set: HashSet<u64> = HashSet::new();
        let mut freed_total = 0usize;
        let mut lost = 0.0f64;
        let mut need_slot = self.nodes.len() >= self.cfg.max_nodes;
        let free = self.cfg.budget_bytes.saturating_sub(self.bytes());
        while need > free + freed_total || need_slot {
            let victim = self
                .scores(&removed_set, &protect)
                .into_iter()
                .min_by(|a, b| a.score.total_cmp(&b.score).then(a.key.cmp(&b.key)));
            let Some(victim) = victim else {
                self.stats.rejected += 1;
                return Consider::Rejected(Reject::NoRoom);
            };
            // What the candidate would be worth once this victim is gone (a victim that is its own ancestor raises its
            // saving) against everything given up so far: take victims while the sacrifice stays smaller than the gain.
            let mut after = removed_set.clone();
            after.insert(victim.key);
            if lost + victim.value >= self.candidate_value(&path, tail_len, frontier, &after) {
                self.stats.rejected += 1;
                return Consider::Rejected(Reject::NotWorth);
            }
            lost += victim.value;
            freed_total += victim.freed;
            removed_set.insert(victim.key);
            removed.push(victim.key);
            need_slot = false;
        }
        for key in removed {
            self.evict_keeping(key, &protect);
        }
        Consider::Admit(Candidate { key, path, tail_len, missing, frontier })
    }

    /// Expected tokens saved by a node at the end of `path` (against its nearest surviving ancestor).
    fn candidate_value(&self, path: &[u64], tail_len: usize, frontier: bool, removed: &HashSet<u64>) -> f64 {
        let g = self.cfg.block_tokens;
        let upto = if tail_len > 0 { path.len() } else { path.len() - 1 };
        let anc = (0..upto)
            .rev()
            .find(|&i| self.nodes.contains_key(&path[i]) && !removed.contains(&path[i]))
            .map_or(0, |i| (i + 1) * g);
        let marginal = (path.len() * g + tail_len - anc) as f64;
        let p = if frontier { self.cfg.policy.frontier_prior } else { self.cfg.policy.interior_prior };
        p * marginal
    }

    /// Insert an admitted candidate. `tokens` are the same tokens that were considered; `blocks` hold exactly the
    /// candidate's missing blocks. The real sizes may differ from the estimates: the budget is enforced again and the
    /// new node may be the entry that goes.
    pub fn commit(&mut self, candidate: Candidate, tokens: &[i32], state: N, blocks: Vec<(usize, B)>) -> Result<(), Reject> {
        if candidate.tail_len != 0 {
            return Err(Reject::Mismatch);
        }
        self.insert(candidate, tokens, state, blocks, None, None)
    }

    /// `commit` of a tail node: `tail` holds the cells of the tokens after the last full block. Tail nodes of the same history that
    /// end earlier (a token-wise prefix of this one) are superseded: the next request of the session starts from this one.
    pub fn commit_tail(&mut self, candidate: Candidate, tokens: &[i32], state: N, blocks: Vec<(usize, B)>, tail: B) -> Result<(), Reject> {
        self.commit_tail_keeping(candidate, tokens, state, blocks, tail, None)
    }

    /// `commit_tail` that leaves the tail node ending at `keep_end` tokens standing. The decode-end checkpoint of a request extends
    /// the same request's prompt-end checkpoint; when the client resends the history without the reply's reasoning, the next prompt
    /// shares only the prompt part, so the prompt-end node must survive (the next request's own tails supersede it as usual).
    pub fn commit_tail_keeping(&mut self, candidate: Candidate, tokens: &[i32], state: N, blocks: Vec<(usize, B)>, tail: B, keep_end: Option<usize>) -> Result<(), Reject> {
        if candidate.tail_len == 0 {
            return Err(Reject::Mismatch);
        }
        self.insert(candidate, tokens, state, blocks, Some(tail), keep_end)
    }

    fn insert(&mut self, candidate: Candidate, tokens: &[i32], state: N, blocks: Vec<(usize, B)>, tail: Option<B>, keep_end: Option<usize>) -> Result<(), Reject> {
        let g = self.cfg.block_tokens;
        if tokens.len() != candidate.path.len() * g + candidate.tail_len
            || blocks.len() != candidate.missing.len()
            || blocks.iter().zip(&candidate.missing).any(|((j, _), m)| j != m)
            || candidate.missing.iter().any(|j| self.blocks.contains_key(&candidate.path[*j]))
            || self.nodes.contains_key(&candidate.key)
        {
            return Err(Reject::Mismatch);
        }
        for (j, payload) in blocks {
            let bytes = payload.byte_size();
            self.block_bytes += bytes;
            self.blocks.insert(candidate.path[j], Block { tokens: tokens[j * g..(j + 1) * g].into(), payload, bytes, refs: 0 });
        }
        for h in &candidate.path {
            self.orphans.remove(h);
            match self.blocks.get_mut(h) {
                Some(block) => block.refs += 1,
                // a present block vanished between consider and commit: impossible while the caller is single-threaded
                None => return Err(Reject::Mismatch),
            }
        }
        let superseded = if candidate.tail_len > 0 { self.superseded_tails(&candidate.path, tokens, keep_end) } else { Vec::new() };
        let tail = tail.map(|payload| Tail { tokens: tokens[tokens.len() - candidate.tail_len..].into(), payload });
        let bytes = state.byte_size() + tail.as_ref().map_or(0, |t| t.payload.byte_size());
        self.node_bytes += bytes;
        if tail.is_some() {
            self.tails.entry(*candidate.path.last().expect("a tail extends a block")).or_default().push(candidate.key);
        }
        self.nodes.insert(
            candidate.key,
            Node {
                path: candidate.path.into_boxed_slice(),
                tail,
                payload: state,
                bytes,
                touched: self.clock,
                last_used_ms: self.now_ms,
                hit_mass: 0.0,
                hit_stamp: self.clock,
                hits: 0,
                shared_hits: 0,
                frontier: candidate.frontier,
            },
        );
        self.stats.admitted += 1;
        for old in superseded {
            self.evict(old);
        }
        self.enforce_budget(candidate.key);
        Ok(())
    }

    /// Tail nodes whose tokens are a strict prefix of `tokens` (the history this tail node continues).
    fn superseded_tails(&self, path: &[u64], tokens: &[i32], keep_end: Option<usize>) -> Vec<u64> {
        let g = self.cfg.block_tokens;
        let mut out = Vec::new();
        for (j, parent) in path.iter().enumerate() {
            let start = (j + 1) * g;
            for key in self.tails.get(parent).into_iter().flatten() {
                let Some(tail) = self.nodes.get(key).and_then(|n| n.tail.as_ref()) else { continue };
                let end = start + tail.tokens.len();
                if end < tokens.len() && Some(end) != keep_end && tokens[start..end] == *tail.tokens {
                    out.push(*key);
                }
            }
        }
        out
    }

    fn enforce_budget(&mut self, fresh: u64) {
        while self.bytes() > self.cfg.budget_bytes || self.nodes.len() > self.cfg.max_nodes {
            let victim = self
                .scores(&HashSet::new(), &HashSet::new())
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

    fn release_orphans(&mut self) {
        for h in std::mem::take(&mut self.orphans) {
            if self.blocks.get(&h).is_some_and(|b| b.refs == 0) {
                if let Some(block) = self.blocks.remove(&h) {
                    self.block_bytes -= block.bytes;
                }
            }
        }
    }

    /// Remove a node and every block only it covered.
    fn evict(&mut self, key: u64) {
        self.evict_keeping(key, &HashSet::new());
    }

    /// `evict`, except that blocks in `keep` stay (as orphans) when this was their last node.
    fn evict_keeping(&mut self, key: u64, keep: &HashSet<u64>) {
        let Some(node) = self.nodes.remove(&key) else { return };
        self.node_bytes -= node.bytes;
        self.stats.evicted += 1;
        if node.tail.is_some() {
            if let Some(parent) = node.path.last() {
                if let Some(list) = self.tails.get_mut(parent) {
                    list.retain(|k| *k != key);
                    if list.is_empty() {
                        self.tails.remove(parent);
                    }
                }
            }
        }
        for h in node.path.iter() {
            let gone = match self.blocks.get_mut(h) {
                Some(block) => {
                    block.refs -= 1;
                    block.refs == 0
                }
                None => false,
            };
            if gone && keep.contains(h) {
                self.orphans.insert(*h);
            } else if gone {
                if let Some(block) = self.blocks.remove(h) {
                    self.block_bytes -= block.bytes;
                }
            }
        }
    }

    /// Drop everything (the device state the payloads were taken from is gone or suspect).
    pub fn clear(&mut self) {
        self.orphans.clear();
        self.blocks.clear();
        self.nodes.clear();
        self.tails.clear();
        self.node_bytes = 0;
        self.block_bytes = 0;
    }

    /// Change the budget (e.g. the operator or the memory guard); evicts down to it.
    pub fn set_budget(&mut self, bytes: usize) {
        self.cfg.budget_bytes = bytes;
        self.enforce_budget(0);
    }

    #[cfg(test)]
    pub(crate) fn check_invariants(&self) {
        let mut refs: HashMap<u64, u32> = HashMap::new();
        let mut node_bytes = 0;
        for node in self.nodes.values() {
            node_bytes += node.bytes;
            for h in node.path.iter() {
                assert!(self.blocks.contains_key(h), "a node's block is missing");
                *refs.entry(*h).or_default() += 1;
            }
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

fn decayed(value: f64, age: u64, half_life: f64) -> f64 {
    if value == 0.0 {
        0.0
    } else {
        value * 0.5f64.powf(age as f64 / half_life)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prefix_cache::hash::chain;

    #[derive(Debug)]
    struct Payload(usize);
    impl ByteSize for Payload {
        fn byte_size(&self) -> usize {
            self.0
        }
    }
    const G: usize = 8;
    const STATE: usize = 100;
    const BLOCK: usize = 30;

    fn store(budget: usize) -> PrefixStore<Payload, Payload> {
        PrefixStore::new(StoreConfig { block_tokens: G, budget_bytes: budget, max_nodes: 64, policy: PolicyParams::default() })
    }
    fn tokens(session: i32, shared_blocks: usize, blocks: usize) -> Vec<i32> {
        // `shared_blocks` identical leading blocks, then blocks private to `session`
        let mut t = Vec::new();
        for j in 0..blocks {
            for i in 0..G {
                t.push(if j < shared_blocks { (j * G + i) as i32 } else { session * 10_000 + (j * G + i) as i32 });
            }
        }
        t
    }
    /// Insert the node at `blocks` of `t` the way the serving code does. `Exists` stands for "now cached".
    fn put(s: &mut PrefixStore<Payload, Payload>, t: &[i32], blocks: usize, frontier: bool) -> Consider {
        let prefix = &t[..blocks * G];
        match s.consider(prefix, frontier, STATE, BLOCK) {
            Consider::Admit(c) => {
                let blocks_in: Vec<(usize, Payload)> = c.missing.iter().map(|j| (*j, Payload(BLOCK))).collect();
                s.commit(c, prefix, Payload(STATE), blocks_in).unwrap();
                s.check_invariants();
                Consider::Exists
            }
            other => other,
        }
    }

    #[test]
    fn a_request_resumes_from_the_deepest_node_of_any_session() {
        let mut s = store(10_000);
        let a = tokens(1, 2, 5);
        let b = tokens(2, 2, 5);
        assert_eq!(put(&mut s, &a, 2, false), Consider::Exists);
        assert_eq!(put(&mut s, &a, 5, true), Consider::Exists);
        // session B shares the first two blocks only
        let m = s.longest_match(&b, b.len()).unwrap();
        assert_eq!(m.tokens, 2 * G);
        let m = s.longest_match(&a, a.len()).unwrap();
        assert_eq!(m.tokens, 5 * G);
        // the limit keeps the last prompt token out of the cached part
        assert_eq!(s.longest_match(&a, 5 * G - 1).unwrap().tokens, 2 * G);
        assert_eq!(s.longest_match(&a, G - 1), None);
        // an unrelated prompt matches nothing, and so does a prompt shorter than a block
        assert_eq!(s.longest_match(&tokens(3, 0, 5), 40), None);
        assert_eq!(s.longest_match(&a[..G - 1], G - 1), None);
    }

    #[test]
    fn common_prefixes_are_stored_once() {
        let mut s = store(100_000);
        let a = tokens(1, 4, 6);
        let b = tokens(2, 4, 6);
        put(&mut s, &a, 6, true);
        let after_a = s.block_bytes();
        assert_eq!(after_a, 6 * BLOCK);
        put(&mut s, &b, 6, true);
        // B adds its two private blocks only
        assert_eq!(s.block_bytes(), 8 * BLOCK);
        assert_eq!(s.block_count(), 8);
        assert_eq!(s.node_bytes(), 2 * STATE);
        // the shared blocks are referenced by both nodes
        let ma = s.longest_match(&a, a.len()).unwrap();
        let mb = s.longest_match(&b, b.len()).unwrap();
        assert_ne!(ma.key, mb.key);
        assert_eq!(s.blocks_from(ma.key, 4).unwrap().len(), 2);
        assert_eq!(s.blocks_from(ma.key, 0).unwrap().len(), 6);
        s.check_invariants();
    }

    #[test]
    fn a_node_with_descendants_is_a_branch_point_and_a_frontier_is_not() {
        let mut s = store(100_000);
        let a = tokens(1, 2, 5);
        let b = tokens(2, 2, 5);
        put(&mut s, &a, 2, false);
        put(&mut s, &a, 5, true);
        let shared = s.longest_match(&b, b.len()).unwrap();
        let own = s.longest_match(&a, a.len()).unwrap();
        assert!(s.is_branch_point(shared.key), "A's chain continues below the shared prefix");
        assert!(!s.is_branch_point(own.key));
        s.record_hit(&shared);
        s.record_hit(&own);
        assert_eq!(s.stats().shared_hits, 1);
        assert_eq!(s.stats().hits, 2);
        // once B has built its own chain the shared node has two branches below it
        put(&mut s, &b, 5, true);
        assert!(s.is_branch_point(shared.key));
        assert!(!s.is_branch_point(0xdead));
    }

    /// Insert a tail node (a checkpoint between two grid points) the way the serving code does.
    fn put_tail(s: &mut PrefixStore<Payload, Payload>, t: &[i32], len: usize) -> Consider {
        let prefix = &t[..len];
        match s.consider_tail(prefix, true, STATE, BLOCK) {
            Consider::Admit(c) => {
                let blocks_in: Vec<(usize, Payload)> = c.missing.iter().map(|j| (*j, Payload(BLOCK))).collect();
                s.commit_tail(c, prefix, Payload(STATE), blocks_in, Payload(BLOCK / 2)).unwrap();
                s.check_invariants();
                Consider::Exists
            }
            other => other,
        }
    }

    /// Insert a tail node that leaves the tail ending at `keep` standing (the decode-end checkpoint of a request).
    fn put_tail_keeping(s: &mut PrefixStore<Payload, Payload>, t: &[i32], len: usize, keep: usize) {
        let prefix = &t[..len];
        match s.consider_tail(prefix, true, STATE, BLOCK) {
            Consider::Admit(c) => {
                let blocks_in: Vec<(usize, Payload)> = c.missing.iter().map(|j| (*j, Payload(BLOCK))).collect();
                s.commit_tail_keeping(c, prefix, Payload(STATE), blocks_in, Payload(BLOCK / 2), Some(keep)).unwrap();
                s.check_invariants();
            }
            other => panic!("not admitted: {other:?}"),
        }
    }

    #[test]
    fn the_prompt_end_checkpoint_survives_the_decode_end_checkpoint_of_its_request() {
        let mut s = store(100_000);
        let a = tokens(1, 2, 8);
        put(&mut s, &a, 3, true);
        // the prompt ended 5 tokens after the third grid point, the decode added 4 more
        assert_eq!(put_tail(&mut s, &a, 3 * G + 5), Consider::Exists);
        let before = s.node_count();
        put_tail_keeping(&mut s, &a, 3 * G + 9, 3 * G + 5);
        assert_eq!(s.node_count(), before + 1, "the decode end is added and the prompt end stays");
        // the next prompt resends the prompt but not the reply: it continues from the prompt end
        let mut next = a[..3 * G + 5].to_vec();
        next.extend_from_slice(&[900, 901, 902]);
        let m = s.longest_match(&next, next.len()).unwrap();
        assert_eq!(m.tokens, 3 * G + 5);
        // the next request's own prompt-end checkpoint supersedes the earlier prompt end as before
        assert_eq!(put_tail(&mut s, &next, 3 * G + 7), Consider::Exists);
        let m = s.longest_match(&next, next.len()).unwrap();
        assert_eq!(m.tokens, 3 * G + 7);
    }

    #[test]
    fn a_checkpoint_between_two_grid_points_is_matched_exactly_and_supersedes_the_one_before_it() {
        let mut s = store(100_000);
        let a = tokens(1, 2, 8);
        put(&mut s, &a, 3, true);
        // the request ended 5 tokens after the third grid point
        assert_eq!(put_tail(&mut s, &a, 3 * G + 5), Consider::Exists);
        let m = s.longest_match(&a, a.len()).unwrap();
        assert_eq!(m.tokens, 3 * G + 5, "the tail node is deeper than the grid node under it");
        assert_eq!(s.node_tokens(m.key), Some(3 * G + 5));
        let (_, first, len) = s.tail_of(m.key).unwrap();
        assert_eq!((first, len), (3 * G, 5));
        assert_eq!(s.blocks_from(m.key, 2).unwrap().len(), 1, "its full blocks are the grid node's");
        // the limit keeps it out when the prompt is too short to resume from it
        assert_eq!(s.longest_match(&a, 3 * G + 4).unwrap().tokens, 3 * G);
        // tokens that differ inside the tail do not match
        let mut other = a.clone();
        other[3 * G + 2] += 1;
        assert_eq!(s.longest_match(&other, other.len()).unwrap().tokens, 3 * G);
        // the next request of the session ends later: its node supersedes the first one
        let nodes = s.node_count();
        assert_eq!(put_tail(&mut s, &a, 3 * G + 7), Consider::Exists);
        assert_eq!(s.node_count(), nodes, "one added, one superseded");
        assert_eq!(s.longest_match(&a, a.len()).unwrap().tokens, 3 * G + 7);
        // a tail that starts a new block after a later grid point supersedes it too
        put(&mut s, &a, 4, true);
        assert_eq!(put_tail(&mut s, &a, 4 * G + 3), Consider::Exists);
        assert_eq!(s.longest_match(&a, a.len()).unwrap().tokens, 4 * G + 3);
        assert_eq!(s.longest_match(&a, 4 * G + 2).unwrap().tokens, 4 * G, "the older tails are gone, the grid nodes remain");
        // summaries and router queries only know grid nodes
        assert!(s.heads().iter().all(|h| h.1 % G == 0));
        assert_eq!(s.heads_by_value().len(), s.heads().len());
        assert_eq!(s.prefix_match(&crate::prefix_cache::hash::chain(&a, G)), 4 * G);
        s.check_invariants();
    }

    #[test]
    fn evicting_a_tail_node_removes_it_from_the_index_and_frees_its_tail() {
        let mut s = store(100_000);
        let a = tokens(1, 0, 6);
        put(&mut s, &a, 2, false);
        put_tail(&mut s, &a, 2 * G + 6);
        let m = s.longest_match(&a, a.len()).unwrap();
        assert_eq!(m.tokens, 2 * G + 6);
        let before = s.bytes();
        s.evict(m.key);
        s.check_invariants();
        assert_eq!(s.bytes(), before - STATE - BLOCK / 2);
        assert_eq!(s.longest_match(&a, a.len()).unwrap().tokens, 2 * G);
        assert!(s.tail_of(m.key).is_none());
    }

    #[test]
    fn a_tail_node_competes_by_value_like_any_other_and_a_budget_squeeze_keeps_the_newest_frontier() {
        // room for about three single-block nodes
        let mut s = store(3 * (STATE + BLOCK) + 10);
        for session in 1..=6 {
            s.tick(10);
            let t = tokens(session, 0, 2);
            put_tail(&mut s, &t, G + 3);
            assert!(s.bytes() <= s.config().budget_bytes);
            s.check_invariants();
        }
        let newest = tokens(6, 0, 2);
        assert_eq!(s.longest_match(&newest, newest.len()).unwrap().tokens, G + 3);
    }

    const MINUTE: u64 = 60_000;

    #[test]
    fn a_session_is_kept_for_the_retention_time_and_dropped_after_it() {
        let mut s = store(100_000);
        let a = tokens(1, 0, 4);
        s.tick_at(a.len(), 0);
        put(&mut s, &a, 4, true);
        // 59 minutes idle: still there
        s.set_now(59 * MINUTE);
        assert_eq!(s.expire(), 0);
        assert!(s.longest_match(&a, a.len() + 1).is_some());
        // a request that uses it renews the clock
        s.tick_at(a.len(), 59 * MINUTE);
        let m = s.longest_match(&a, a.len()).unwrap();
        s.record_hit(&m);
        s.set_now(100 * MINUTE);
        assert_eq!(s.expire(), 0, "41 minutes since the last use");
        // 61 minutes without a request: gone, with its blocks
        s.set_now(121 * MINUTE);
        assert_eq!(s.expire(), 1);
        assert_eq!((s.node_count(), s.block_count(), s.bytes()), (0, 0, 0));
        assert_eq!((s.stats().expired, s.stats().evicted), (1, 1));
        s.check_invariants();
    }

    #[test]
    fn retention_zero_never_expires() {
        let mut s = PrefixStore::<Payload, Payload>::new(StoreConfig { block_tokens: G, budget_bytes: 100_000, max_nodes: 64, policy: PolicyParams { retention_ms: 0, ..PolicyParams::default() } });
        let a = tokens(1, 0, 2);
        put(&mut s, &a, 2, true);
        s.set_now(1_000_000 * MINUTE);
        assert_eq!(s.expire(), 0);
        assert_eq!(s.node_count(), 1);
    }

    #[test]
    fn when_the_budget_runs_out_the_session_idle_longest_is_displaced_first() {
        // room for two 3-block sessions (3 blocks + state = 190 bytes each), not three
        let mut s = store(2 * (3 * BLOCK + STATE) + 20);
        let (a, b, c) = (tokens(1, 0, 3), tokens(2, 0, 3), tokens(3, 0, 3));
        s.tick_at(a.len(), 0);
        put(&mut s, &a, 3, true);
        s.tick_at(b.len(), 30 * MINUTE);
        put(&mut s, &b, 3, true);
        // A has been idle for 40 minutes, B for 10: C displaces A, not B
        s.tick_at(c.len(), 40 * MINUTE);
        assert_eq!(put(&mut s, &c, 3, true), Consider::Exists);
        assert!(s.longest_match(&a, a.len() + 1).is_none(), "the oldest session was displaced");
        assert!(s.longest_match(&b, b.len() + 1).is_some(), "the newer session stays");
        assert!(s.longest_match(&c, c.len() + 1).is_some());
        s.check_invariants();
    }

    #[test]
    fn an_existing_node_is_only_touched() {
        let mut s = store(10_000);
        let a = tokens(1, 0, 3);
        put(&mut s, &a, 3, true);
        let before = (s.bytes(), s.stats().admitted);
        assert_eq!(s.consider(&a, true, STATE, BLOCK), Consider::Exists);
        assert_eq!((s.bytes(), s.stats().admitted), before);
        assert_eq!(s.stats().already_cached, 1);
    }

    #[test]
    fn eviction_frees_a_block_only_when_no_node_covers_it() {
        let mut s = store(100_000);
        let a = tokens(1, 4, 6);
        let b = tokens(2, 4, 6);
        put(&mut s, &a, 6, true);
        put(&mut s, &b, 6, true);
        let ma = s.longest_match(&a, a.len()).unwrap();
        s.evict(ma.key);
        s.check_invariants();
        // the four shared blocks survive for B, A's two private ones are gone
        assert_eq!(s.block_count(), 6);
        assert_eq!(s.longest_match(&a, a.len()), None);
        assert_eq!(s.longest_match(&b, b.len()).unwrap().tokens, 6 * G);
        let mb = s.longest_match(&b, b.len()).unwrap();
        s.evict(mb.key);
        assert_eq!((s.block_count(), s.bytes()), (0, 0));
    }

    #[test]
    fn a_full_store_evicts_the_least_valuable_entry_for_a_more_valuable_one() {
        // room for about two single-block nodes
        let mut s = store(2 * (STATE + BLOCK) + 10);
        let old = tokens(1, 0, 1);
        let other = tokens(2, 0, 1);
        put(&mut s, &old, 1, true);
        put(&mut s, &other, 1, true);
        for _ in 0..200 {
            s.tick(10);
        }
        // `old` idles for 200 requests while `other` is used again and again
        for _ in 0..3 {
            s.tick(10);
            let m = s.longest_match(&other, other.len() + 1).unwrap();
            s.record_hit_as(&m, false);
        }
        let fresh = tokens(3, 0, 1);
        assert_eq!(put(&mut s, &fresh, 1, true), Consider::Exists, "a new frontier beats an idle one");
        assert!(s.longest_match(&old, 100).is_none(), "the idle entry went");
        assert!(s.longest_match(&other, 100).is_some(), "the used entry stayed");
        assert!(s.longest_match(&fresh, 100).is_some());
        assert_eq!(s.stats().evicted, 1);
        assert!(s.bytes() <= s.config().budget_bytes);
    }

    #[test]
    fn a_low_value_candidate_does_not_evict_a_hot_entry() {
        let mut s = store(STATE + BLOCK + 10);
        let hot = tokens(1, 0, 1);
        put(&mut s, &hot, 1, true);
        for _ in 0..4 {
            s.tick(10);
            let m = s.longest_match(&hot, 100).unwrap();
            s.record_hit_as(&m, true);
        }
        // an interior (non-frontier) candidate of another prompt is worth far less than the shared, used root
        let cold = tokens(2, 0, 1);
        assert_eq!(s.consider(&cold, false, STATE, BLOCK), Consider::Rejected(Reject::NotWorth));
        assert!(s.longest_match(&hot, 100).is_some());
        assert_eq!(s.stats().rejected, 1);
        assert_eq!(s.stats().evicted, 0);
    }

    #[test]
    fn an_entry_bigger_than_the_budget_is_refused_up_front() {
        let mut s = store(100);
        let a = tokens(1, 0, 2);
        assert_eq!(s.consider(&a, true, STATE, BLOCK), Consider::Rejected(Reject::TooLarge));
        assert_eq!(s.bytes(), 0);
    }

    #[test]
    fn a_hit_by_another_session_makes_a_shared_root_outlive_private_leaves() {
        // budget for the shared root chain + 3 private frontier leaves
        let mut s = store(STATE * 5 + BLOCK * 8);
        let root = tokens(0, 2, 2);
        put(&mut s, &root, 2, false);
        // sessions branch off the root, one after the other; every new session hits the root
        for session in 1..=6 {
            s.tick(100);
            let t = tokens(session, 2, 4);
            let m = s.longest_match(&t, t.len()).unwrap();
            assert!(m.tokens >= 2 * G);
            s.record_hit_as(&m, true);
            put(&mut s, &t, 4, true);
            s.check_invariants();
            assert!(s.bytes() <= s.config().budget_bytes);
        }
        // the root survives all the churn, the oldest private leaves went
        assert_eq!(s.longest_match(&root, root.len()).map(|m| m.tokens), Some(2 * G));
        assert!(s.longest_match(&tokens(1, 2, 4), 100).map(|m| m.tokens) == Some(2 * G), "session 1's leaf was evicted");
        assert_eq!(s.longest_match(&tokens(6, 2, 4), 100).map(|m| m.tokens), Some(4 * G), "the newest leaf stays");
    }

    #[test]
    fn thinning_a_chain_keeps_the_deepest_node_and_the_blocks_it_needs() {
        let mut s = store(6 * STATE + 12 * BLOCK);
        let long = tokens(1, 0, 12);
        for k in 1..=12 {
            s.tick(100);
            put(&mut s, &long, k, k == 12);
            assert!(s.bytes() <= s.config().budget_bytes);
        }
        s.check_invariants();
        // the frontier is cached with its whole chain of blocks
        let m = s.longest_match(&long, long.len()).unwrap();
        assert_eq!(m.tokens, 12 * G);
        assert_eq!(s.blocks_from(m.key, 0).unwrap().len(), 12);
        assert!(s.node_count() <= 6, "{} nodes", s.node_count());
    }

    #[test]
    fn the_budget_is_enforced_again_when_the_real_payload_is_bigger_than_the_estimate() {
        let mut s = store(STATE + BLOCK + 10);
        let a = tokens(1, 0, 1);
        match s.consider(&a, true, STATE, BLOCK) {
            Consider::Admit(c) => {
                s.commit(c, &a, Payload(STATE * 3), vec![(0, Payload(BLOCK))]).unwrap();
            }
            other => panic!("{other:?}"),
        }
        assert_eq!(s.bytes(), 0, "the oversized node was dropped at once");
        assert_eq!(s.stats().rejected_after_build, 1);
        s.check_invariants();
    }

    #[test]
    fn commit_refuses_blocks_that_are_not_the_candidates() {
        let mut s = store(10_000);
        let a = tokens(1, 0, 2);
        let Consider::Admit(c) = s.consider(&a, true, STATE, BLOCK) else { panic!() };
        assert_eq!(c.missing, vec![0, 1]);
        assert_eq!(s.commit(c, &a, Payload(STATE), vec![(0, Payload(BLOCK))]), Err(Reject::Mismatch));
        assert_eq!(s.bytes(), 0);
    }

    #[test]
    fn a_colliding_block_is_never_cached_or_matched() {
        let mut s = store(10_000);
        let a = tokens(1, 0, 1);
        put(&mut s, &a, 1, true);
        // forge a block under a's chain value that holds other tokens
        let h = chain(&a, G)[0];
        s.blocks.get_mut(&h).unwrap().tokens = vec![9; G].into();
        assert_eq!(s.longest_match(&a, 100), None);
        assert_eq!(s.consider(&a, true, STATE, BLOCK), Consider::Rejected(Reject::Collision));
    }

    #[test]
    fn the_node_cap_makes_room_by_value() {
        let mut s = PrefixStore::<Payload, Payload>::new(StoreConfig {
            block_tokens: G,
            budget_bytes: 1 << 20,
            max_nodes: 2,
            policy: PolicyParams::default(),
        });
        for session in 1..=4 {
            s.tick(10);
            put(&mut s, &tokens(session, 0, 1), 1, true);
            assert!(s.node_count() <= 2);
        }
        s.check_invariants();
        assert!(s.longest_match(&tokens(4, 0, 1), 100).is_some());
        assert!(s.longest_match(&tokens(1, 0, 1), 100).is_none());
    }

    #[test]
    fn prefix_match_reports_the_deepest_known_chain_value() {
        let mut s = store(100_000);
        let a = tokens(1, 3, 6);
        put(&mut s, &a, 3, false);
        put(&mut s, &a, 6, true);
        let c = chain(&a, G);
        assert_eq!(s.prefix_match(&c), 6 * G);
        assert_eq!(s.prefix_match(&c[..4]), 3 * G);
        assert_eq!(s.prefix_match(&c[..2]), 0);
        let other = chain(&tokens(2, 3, 6), G);
        assert_eq!(s.prefix_match(&other), 3 * G);
        assert_eq!(s.prefix_match(&[]), 0);
        assert_eq!(s.heads().iter().map(|h| h.1).collect::<Vec<_>>(), vec![6 * G, 3 * G]);
        assert_eq!(s.heads_by_value().len(), 2);
    }

    #[test]
    fn shrinking_the_budget_evicts_down_to_it() {
        let mut s = store(100_000);
        for session in 1..=5 {
            s.tick(10);
            put(&mut s, &tokens(session, 0, 2), 2, true);
        }
        assert_eq!(s.node_count(), 5);
        s.set_budget(2 * (STATE + 2 * BLOCK));
        assert!(s.bytes() <= 2 * (STATE + 2 * BLOCK));
        assert_eq!(s.node_count(), 2);
        s.check_invariants();
        s.clear();
        assert_eq!((s.bytes(), s.node_count(), s.block_count()), (0, 0, 0));
    }

    #[test]
    fn a_long_agent_session_costs_a_sparse_chain_not_a_node_per_block() {
        // one session growing 1..=40 blocks, frontier each time; budget for ~8 states
        let mut s = store(8 * STATE + 40 * BLOCK);
        let t = tokens(1, 0, 40);
        for k in 1..=40 {
            s.tick(100);
            if let Some(m) = s.longest_match(&t, k * G) {
                s.record_hit_as(&m, false);
            }
            put(&mut s, &t, k, true);
            assert!(s.bytes() <= s.config().budget_bytes);
        }
        s.check_invariants();
        let m = s.longest_match(&t, t.len()).unwrap();
        assert_eq!(m.tokens, 40 * G, "the frontier is always kept");
        assert!(s.node_count() <= 8);
        // the surviving ancestors are spread, not clustered at the tail only
        let depths: Vec<usize> = s.heads().iter().map(|h| h.1 / G).collect();
        assert!(depths.iter().any(|d| *d < 39), "{depths:?}");
    }

    /// The pool at the production size, model-free: 12 agent sessions behind one runtime, an 8k shared system prompt, histories
    /// growing by 4k tokens per request up to 180k, interleaved round robin, 2048-token blocks, the sizes a real node and block have
    /// (127 MB of state, 29 MB per block) against a 13 GB budget. Checks the budget, the hit rate, the cost of the policy and of a
    /// lookup over a 180k-token prompt.
    #[test]
    #[ignore = "scale simulation, seconds in release: cargo test --release -p leleka-runtime --lib -- --ignored twelve_sessions"]
    fn twelve_sessions_growing_to_180k_tokens_stay_inside_the_budget_and_the_lookup_stays_fast() {
        const BLOCK_TOKENS: usize = 2048;
        const STATE_BYTES: usize = 127 << 20;
        const BLOCK_BYTES: usize = 29 << 20;
        let mut s = PrefixStore::<Payload, Payload>::new(StoreConfig {
            block_tokens: BLOCK_TOKENS,
            budget_bytes: 13 << 30,
            max_nodes: 1024,
            policy: PolicyParams::default(),
        });
        let token = |session: i32, i: usize| -> i32 {
            if i < 4 * BLOCK_TOKENS { (i as i32 * 31) % 247_000 + 1 } else { ((i64::from(session) * 1_000_003 + i as i64 * 7919) % 247_000 + 1) as i32 }
        };
        let sessions = 12;
        let mut lengths = vec![8_192usize; sessions];
        let (mut match_us, mut policy_us) = (Vec::new(), Vec::new());
        let (mut reused, mut prompt_total) = (0usize, 0usize);
        for _round in 0..43 {
            for session in 0..sessions {
                let n = lengths[session];
                let prompt: Vec<i32> = (0..n).map(|i| token(session as i32, i)).collect();
                s.tick(n);
                let limit = n - 1;
                let started = std::time::Instant::now();
                let hit = s.longest_match(&prompt, limit);
                match_us.push(started.elapsed().as_secs_f64() * 1e6);
                let resume = hit.map_or(0, |m| m.tokens);
                match hit {
                    Some(m) => s.record_hit(&m),
                    None => s.record_miss(),
                }
                reused += resume;
                prompt_total += limit;
                let last_grid = limit / BLOCK_TOKENS * BLOCK_TOKENS;
                let started = std::time::Instant::now();
                let mut end = (resume / BLOCK_TOKENS + 1) * BLOCK_TOKENS;
                while end <= last_grid {
                    if let Consider::Admit(c) = s.consider(&prompt[..end], end == last_grid, STATE_BYTES, BLOCK_BYTES) {
                        let blocks = c.missing.iter().map(|j| (*j, Payload(BLOCK_BYTES))).collect();
                        s.commit(c, &prompt[..end], Payload(STATE_BYTES), blocks).unwrap();
                    }
                    end += BLOCK_TOKENS;
                }
                policy_us.push(started.elapsed().as_secs_f64() * 1e6);
                assert!(s.bytes() <= s.config().budget_bytes);
                lengths[session] += 4_096;
            }
        }
        s.check_invariants();
        let longest = lengths.iter().max().copied().unwrap();
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
        let max = |v: &[f64]| v.iter().cloned().fold(0.0, f64::max);
        eprintln!(
            "scale: {} requests, longest prompt {longest}; reuse {:.1}%; lookup mean {:.0} us max {:.0} us; policy per request mean {:.0} us max {:.0} us;              nodes {} blocks {} bytes {} MiB of {}; admitted {} rejected {} evicted {}",
            match_us.len(),
            100.0 * reused as f64 / prompt_total as f64,
            mean(&match_us), max(&match_us), mean(&policy_us), max(&policy_us),
            s.node_count(), s.block_count(), s.bytes() >> 20, s.config().budget_bytes >> 20,
            s.stats().admitted, s.stats().rejected, s.stats().evicted
        );
        assert!(longest >= 170_000);
        // the cache is smaller than the sum of the histories (12 x ~90k tokens on average = 15 GB of blocks alone): it must have chosen
        assert!(s.stats().evicted > 0 || s.stats().rejected > 0);
        // a lookup over a 180k-token prompt (hashing and comparing every token) is milliseconds even in a debug build
        assert!(max(&match_us) < 200_000.0, "{} us", max(&match_us));
        assert!(max(&policy_us) < 2_000_000.0, "{} us", max(&policy_us));
        // sessions keep resuming close to their frontier: the hit rate stays high
        assert!(reused as f64 / prompt_total as f64 > 0.5);
    }
}
