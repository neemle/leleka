//! Moved out of the parent module by STRA-338: impl PrefixStore (2).

#[allow(unused_imports)]
use super::*;

impl<N: ByteSize, B: ByteSize> PrefixStore<N, B> {
    /// Value of every node not in `removed`: expected tokens saved per byte its eviction frees. A node's saving is
    /// measured against its nearest SURVIVING ancestor, so thinning a chain makes what is left worth more.
    /// `protect`: blocks that stay whatever happens (the path of an entry being admitted).
    pub(in super::super) fn scores(
        &self,
        removed: &HashSet<u64>,
        protect: &HashSet<u64>,
    ) -> Vec<Scored> {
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
            let upto = if node.tail.is_some() {
                node.path.len()
            } else {
                node.path.len() - 1
            };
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
            let Some(&anc) = ancestor.get(key) else {
                continue;
            };
            let mut freed = node.bytes;
            for h in node.path.iter() {
                let block = &self.blocks[h];
                if block
                    .refs
                    .saturating_sub(cover.get(h).copied().unwrap_or(0))
                    == 1
                    && !protect.contains(h)
                {
                    freed += block.bytes;
                }
            }
            let marginal = (self.tokens_of(node) - anc) as f64;
            let p = self.probability(node, children.get(key).copied().unwrap_or(0));
            out.push(Scored {
                key: *key,
                score: p * marginal / freed.max(1) as f64,
                value: p * marginal,
                freed,
            });
        }
        out
    }

    /// Decide whether a node for `tokens` (a whole number of blocks) is worth its bytes, making room if so.
    /// `est_state` / `est_block`: the sizes the payloads are expected to have. Evictions made here are final even if
    /// the caller then fails to build the payloads.
    pub fn consider(
        &mut self,
        tokens: &[i32],
        frontier: bool,
        est_state: usize,
        est_block: usize,
    ) -> Consider {
        let g = self.cfg.block_tokens;
        assert!(
            !tokens.is_empty() && tokens.len() % g == 0,
            "a node covers whole blocks"
        );
        self.consider_at(tokens, frontier, est_state, est_block)
    }

    /// `consider` for a checkpoint at the END OF A REQUEST: `tokens` is a whole number of blocks (at least one) plus a tail of
    /// 1..block_tokens tokens. The tail's cells are charged as the same share of a block.
    pub fn consider_tail(
        &mut self,
        tokens: &[i32],
        frontier: bool,
        est_state: usize,
        est_block: usize,
    ) -> Consider {
        let g = self.cfg.block_tokens;
        assert!(
            tokens.len() > g && tokens.len() % g != 0,
            "a tail node extends at least one whole block by a partial one"
        );
        self.consider_at(tokens, frontier, est_state, est_block)
    }

    pub(in super::super) fn consider_at(
        &mut self,
        tokens: &[i32],
        frontier: bool,
        est_state: usize,
        est_block: usize,
    ) -> Consider {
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
        let key = if tail_len == 0 {
            prev
        } else {
            chain_step(prev, &tokens[tokens.len() - tail_len..])
        };
        if let Some(node) = self.nodes.get_mut(&key) {
            node.touched = self.clock;
            node.last_used_ms = self.now_ms;
            self.stats.already_cached += 1;
            return Consider::Exists;
        }
        let need = est_state
            + missing.len() * est_block
            + (est_block as u128 * tail_len as u128 / g as u128) as usize;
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
        Consider::Admit(Candidate {
            key,
            path,
            tail_len,
            missing,
            frontier,
        })
    }

    /// Expected tokens saved by a node at the end of `path` (against its nearest surviving ancestor).
    pub(in super::super) fn candidate_value(
        &self,
        path: &[u64],
        tail_len: usize,
        frontier: bool,
        removed: &HashSet<u64>,
    ) -> f64 {
        let g = self.cfg.block_tokens;
        let upto = if tail_len > 0 {
            path.len()
        } else {
            path.len() - 1
        };
        let anc = (0..upto)
            .rev()
            .find(|&i| self.nodes.contains_key(&path[i]) && !removed.contains(&path[i]))
            .map_or(0, |i| (i + 1) * g);
        let marginal = (path.len() * g + tail_len - anc) as f64;
        let p = if frontier {
            self.cfg.policy.frontier_prior
        } else {
            self.cfg.policy.interior_prior
        };
        p * marginal
    }

    /// Insert an admitted candidate. `tokens` are the same tokens that were considered; `blocks` hold exactly the
    /// candidate's missing blocks. The real sizes may differ from the estimates: the budget is enforced again and the
    /// new node may be the entry that goes.
    pub fn commit(
        &mut self,
        candidate: Candidate,
        tokens: &[i32],
        state: N,
        blocks: Vec<(usize, B)>,
    ) -> Result<(), Reject> {
        if candidate.tail_len != 0 {
            return Err(Reject::Mismatch);
        }
        self.insert(candidate, tokens, state, blocks, None, None)
    }

    /// `commit` of a tail node: `tail` holds the cells of the tokens after the last full block. Tail nodes of the same history that
    /// end earlier (a token-wise prefix of this one) are superseded: the next request of the session starts from this one.
    pub fn commit_tail(
        &mut self,
        candidate: Candidate,
        tokens: &[i32],
        state: N,
        blocks: Vec<(usize, B)>,
        tail: B,
    ) -> Result<(), Reject> {
        self.commit_tail_keeping(candidate, tokens, state, blocks, tail, None)
    }

    /// `commit_tail` that leaves the tail node ending at `keep_end` tokens standing. The decode-end checkpoint of a request extends
    /// the same request's prompt-end checkpoint; when the client resends the history without the reply's reasoning, the next prompt
    /// shares only the prompt part, so the prompt-end node must survive (the next request's own tails supersede it as usual).
    pub fn commit_tail_keeping(
        &mut self,
        candidate: Candidate,
        tokens: &[i32],
        state: N,
        blocks: Vec<(usize, B)>,
        tail: B,
        keep_end: Option<usize>,
    ) -> Result<(), Reject> {
        if candidate.tail_len == 0 {
            return Err(Reject::Mismatch);
        }
        self.insert(candidate, tokens, state, blocks, Some(tail), keep_end)
    }

    pub(in super::super) fn insert(
        &mut self,
        candidate: Candidate,
        tokens: &[i32],
        state: N,
        blocks: Vec<(usize, B)>,
        tail: Option<B>,
        keep_end: Option<usize>,
    ) -> Result<(), Reject> {
        let g = self.cfg.block_tokens;
        if tokens.len() != candidate.path.len() * g + candidate.tail_len
            || blocks.len() != candidate.missing.len()
            || blocks
                .iter()
                .zip(&candidate.missing)
                .any(|((j, _), m)| j != m)
            || candidate
                .missing
                .iter()
                .any(|j| self.blocks.contains_key(&candidate.path[*j]))
            || self.nodes.contains_key(&candidate.key)
        {
            return Err(Reject::Mismatch);
        }
        for (j, payload) in blocks {
            let bytes = payload.byte_size();
            self.block_bytes += bytes;
            self.blocks.insert(
                candidate.path[j],
                Block {
                    tokens: tokens[j * g..(j + 1) * g].into(),
                    payload,
                    bytes,
                    refs: 0,
                },
            );
        }
        for h in &candidate.path {
            self.orphans.remove(h);
            match self.blocks.get_mut(h) {
                Some(block) => block.refs += 1,
                // a present block vanished between consider and commit: impossible while the caller is single-threaded
                None => return Err(Reject::Mismatch),
            }
        }
        let superseded = if candidate.tail_len > 0 {
            self.superseded_tails(&candidate.path, tokens, keep_end)
        } else {
            Vec::new()
        };
        let tail = tail.map(|payload| Tail {
            tokens: tokens[tokens.len() - candidate.tail_len..].into(),
            payload,
        });
        let bytes = state.byte_size() + tail.as_ref().map_or(0, |t| t.payload.byte_size());
        self.node_bytes += bytes;
        if tail.is_some() {
            self.tails
                .entry(*candidate.path.last().expect("a tail extends a block"))
                .or_default()
                .push(candidate.key);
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
    pub(in super::super) fn superseded_tails(
        &self,
        path: &[u64],
        tokens: &[i32],
        keep_end: Option<usize>,
    ) -> Vec<u64> {
        let g = self.cfg.block_tokens;
        let mut out = Vec::new();
        for (j, parent) in path.iter().enumerate() {
            let start = (j + 1) * g;
            for key in self.tails.get(parent).into_iter().flatten() {
                let Some(tail) = self.nodes.get(key).and_then(|n| n.tail.as_ref()) else {
                    continue;
                };
                let end = start + tail.tokens.len();
                if end < tokens.len() && Some(end) != keep_end && tokens[start..end] == *tail.tokens
                {
                    out.push(*key);
                }
            }
        }
        out
    }
}
