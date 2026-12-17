//! Admission to the store: `consider` decides whether a node is worth its bytes (making room if so), `insert` puts
//! an admitted candidate in.

use super::{
    Block, ByteSize, CHAIN_SEED, Candidate, Consider, HashSet, KeptTail, Node, NodePayload, PrefixStore, Reject,
    Scored, Tail, chain_step,
};

impl<N: ByteSize, B: ByteSize> PrefixStore<N, B> {
    /// Note a rejection and report it.
    fn reject(&mut self, why: Reject) -> Consider {
        self.stats.rejected += 1;
        Consider::Rejected(why)
    }

    /// The chain of `tokens`: the hash of every block, the blocks the store does not have yet, and the last hash.
    /// A block that is there with other tokens is a hash collision.
    fn walk_chain(&self, tokens: &[i32]) -> Result<(Vec<u64>, Vec<usize>, u64), Reject> {
        let g = self.cfg.block_tokens;
        let mut path = Vec::with_capacity(tokens.len() / g);
        let mut missing = Vec::new();
        let mut prev = CHAIN_SEED;
        for (j, block) in tokens.chunks_exact(g).enumerate() {
            let h = chain_step(prev, block);
            match self.blocks.get(&h) {
                Some(b) if *b.tokens != *block => return Err(Reject::Collision),
                Some(_) => {}
                None => missing.push(j),
            }
            path.push(h);
            prev = h;
        }
        Ok((path, missing, prev))
    }

    /// The node is already cached: it just counts as used.
    fn touch_existing(&mut self, key: u64) -> bool {
        let Some(session) = self.nodes.get(&key).map(|node| node.session) else {
            return false;
        };
        let node = self.nodes.get_mut(&key).expect("the session id was just read");
        node.touched = self.clock;
        node.last_used_ms = self.now_ms;
        self.stats.already_cached += 1;
        self.use_session(session);
        true
    }

    /// The cheapest node to give up, by value per byte freed (the key breaks a tie).
    fn cheapest_victim(&self, removed: &HashSet<u64>, protect: &HashSet<u64>, floor: u64) -> Option<Scored> {
        self.scores(removed, protect, floor)
            .into_iter()
            .min_by(|a, b| a.score.total_cmp(&b.score).then(a.key.cmp(&b.key)))
    }

    /// The victims to evict so that `need` bytes (and a node slot) fit: take victims while the sacrifice stays
    /// smaller than the candidate's worth. `Err`: there is nothing left to take, or it is not worth it.
    fn select_victims(
        &self,
        need: usize,
        (path, tail_len, frontier): (&[u64], usize, bool),
        protect: &HashSet<u64>,
        floor: u64,
    ) -> Result<Vec<u64>, Reject> {
        let mut removed: Vec<u64> = Vec::new();
        let mut removed_set: HashSet<u64> = HashSet::new();
        let (mut freed_total, mut lost) = (0usize, 0.0f64);
        let mut need_slot = self.nodes.len() >= self.cfg.max_nodes;
        let free = self.cfg.budget_bytes.saturating_sub(self.bytes());
        while need > free + freed_total || need_slot {
            let victim = self.cheapest_victim(&removed_set, protect, floor).ok_or(Reject::NoRoom)?;
            // What the candidate would be worth once this victim is gone (a victim that is its own ancestor raises its
            // saving) against everything given up so far.
            let mut after = removed_set.clone();
            after.insert(victim.key);
            if lost + victim.value >= self.candidate_value(path, tail_len, frontier, &after) {
                return Err(Reject::NotWorth);
            }
            lost += victim.value;
            freed_total += victim.freed;
            removed_set.insert(victim.key);
            removed.push(victim.key);
            need_slot = false;
        }
        Ok(removed)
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
        let (path, missing, prev) = match self.walk_chain(tokens) {
            Ok(walked) => walked,
            Err(why) => return self.reject(why),
        };
        let key = if tail_len == 0 { prev } else { chain_step(prev, &tokens[tokens.len() - tail_len..]) };
        if self.touch_existing(key) {
            return Consider::Exists;
        }
        let need = est_state + missing.len() * est_block + (est_block as u128 * tail_len as u128 / g as u128) as usize;
        if need > self.cfg.budget_bytes {
            return self.reject(Reject::TooLarge);
        }
        let (session, floor) = self.candidate_session(&path, tokens);
        let protect: HashSet<u64> = path.iter().copied().collect();
        match self.select_victims(need, (&path, tail_len, frontier), &protect, floor) {
            Err(why) => return self.reject(why),
            Ok(removed) => removed.into_iter().for_each(|victim| self.evict_keeping(victim, &protect)),
        }
        Consider::Admit(Candidate { key, path, tail_len, missing, frontier, session, floor })
    }

    /// The deepest node that is a token prefix of `tokens`: the state this request would resume from.
    fn resume_point(&self, path: &[u64], tokens: &[i32]) -> Option<u64> {
        let g = self.cfg.block_tokens;
        for i in (0..path.len()).rev() {
            let start = (i + 1) * g;
            for key in self.tails.get(&path[i]).into_iter().flatten() {
                if let Some(tail) = self.nodes.get(key).and_then(|node| node.tail.as_ref())
                    && start + tail.tokens.len() < tokens.len()
                    && tokens[start..start + tail.tokens.len()] == *tail.tokens
                {
                    return Some(*key);
                }
            }
            if self.nodes.contains_key(&path[i]) {
                return Some(path[i]);
            }
        }
        None
    }

    /// The session a candidate belongs to and the clock its victims are judged against: the session of the node the
    /// request resumes from, unless that node is a branch point - a shared prefix several sessions continue below is
    /// nobody's continuation, so the request starts a session of its own there. A fresh session has no past to compare
    /// with, so it discounts nothing: it earns its bytes on their own value.
    fn candidate_session(&mut self, path: &[u64], tokens: &[i32]) -> (u64, u64) {
        if let Some(key) = self.resume_point(path, tokens) {
            let session = self.nodes[&key].session;
            if !self.is_branch_point(key) {
                self.use_session(session);
                return (session, self.sessions[&session].last_seen);
            }
        }
        let session = self.next_session;
        self.next_session += 1;
        (session, 0)
    }

    /// The candidate and the payloads handed over describe the same new node.
    fn candidate_fits(&self, candidate: &Candidate, tokens: &[i32], blocks: &[(usize, B)]) -> bool {
        let g = self.cfg.block_tokens;
        tokens.len() == candidate.path.len() * g + candidate.tail_len
            && blocks.len() == candidate.missing.len()
            && blocks.iter().zip(&candidate.missing).all(|((j, _), m)| j == m)
            && !candidate.missing.iter().any(|j| self.blocks.contains_key(&candidate.path[*j]))
            && !self.nodes.contains_key(&candidate.key)
    }

    /// Store the blocks the candidate was missing.
    fn add_blocks(&mut self, candidate: &Candidate, tokens: &[i32], blocks: Vec<(usize, B)>) {
        let g = self.cfg.block_tokens;
        for (j, payload) in blocks {
            let bytes = payload.byte_size();
            self.block_bytes += bytes;
            self.blocks.insert(
                candidate.path[j],
                Block { tokens: tokens[j * g..(j + 1) * g].into(), payload, bytes, refs: 0 },
            );
        }
    }

    /// The node takes a reference on every block of its path.
    fn hold_path(&mut self, path: &[u64]) -> Result<(), Reject> {
        for h in path {
            self.orphans.remove(h);
            match self.blocks.get_mut(h) {
                Some(block) => block.refs += 1,
                // a present block vanished between consider and commit: impossible while the caller is single-threaded
                None => return Err(Reject::Mismatch),
            }
        }
        Ok(())
    }

    /// Enter the node of the candidate (its blocks are already held).
    fn add_node(&mut self, candidate: Candidate, tokens: &[i32], state: N, tail: Option<B>) {
        let (session, key) = (candidate.session, candidate.key);
        let tail = tail.map(|payload| Tail { tokens: tokens[tokens.len() - candidate.tail_len..].into(), payload });
        let bytes = state.byte_size() + tail.as_ref().map_or(0, |t| t.payload.byte_size());
        self.node_bytes += bytes;
        if tail.is_some() {
            self.tails.entry(*candidate.path.last().expect("a tail extends a block")).or_default().push(key);
        }
        self.nodes.insert(
            key,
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
                session,
            },
        );
        self.hold_session(session);
    }

    pub(in super::super) fn insert(
        &mut self,
        candidate: Candidate,
        tokens: &[i32],
        payload: NodePayload<N, B>,
        tail: Option<KeptTail<B>>,
    ) -> Result<(), Reject> {
        let NodePayload { state, blocks } = payload;
        let (tail, keep_end) = match tail {
            Some(KeptTail { tail, keep_end }) => (Some(tail), keep_end),
            None => (None, None),
        };
        if !self.candidate_fits(&candidate, tokens, &blocks) {
            return Err(Reject::Mismatch);
        }
        let floor = candidate.floor;
        self.add_blocks(&candidate, tokens, blocks);
        self.hold_path(&candidate.path)?;
        let superseded =
            if candidate.tail_len > 0 { self.superseded_tails(&candidate.path, tokens, keep_end) } else { Vec::new() };
        let key = candidate.key;
        self.add_node(candidate, tokens, state, tail);
        self.stats.admitted += 1;
        for old in superseded {
            self.evict(old);
        }
        self.enforce_budget(key, floor);
        Ok(())
    }
}
