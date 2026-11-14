//! Admission decision and commit of prefix-store nodes: `consider` (is a node worth its bytes), the request-end tail
//! variants, the value estimate of a candidate, and `commit` once the caller has built the payloads.

use super::{ByteSize, Candidate, Consider, HashSet, KeptTail, NodePayload, PrefixStore, Reject};

impl<N: ByteSize, B: ByteSize> PrefixStore<N, B> {
    /// Decide whether a node for `tokens` (a whole number of blocks) is worth its bytes, making room if so.
    /// `est_state` / `est_block`: the sizes the payloads are expected to have. Evictions made here are final even if
    /// the caller then fails to build the payloads.
    pub fn consider(&mut self, tokens: &[i32], frontier: bool, est_state: usize, est_block: usize) -> Consider {
        let g = self.cfg.block_tokens;
        assert!(!tokens.is_empty() && tokens.len() % g == 0, "a node covers whole blocks");
        self.consider_at(tokens, frontier, est_state, est_block)
    }

    /// `consider` for a checkpoint at the END OF A REQUEST: `tokens` is a whole number of blocks (at least one) plus a
    /// tail of 1..block_tokens tokens. The tail's cells are charged as the same share of a block.
    pub fn consider_tail(&mut self, tokens: &[i32], frontier: bool, est_state: usize, est_block: usize) -> Consider {
        let g = self.cfg.block_tokens;
        assert!(
            tokens.len() > g && tokens.len() % g != 0,
            "a tail node extends at least one whole block by a partial one"
        );
        self.consider_at(tokens, frontier, est_state, est_block)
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
        self.insert(candidate, tokens, NodePayload { state, blocks }, None)
    }

    /// `commit` of a tail node: `tail` holds the cells of the tokens after the last full block. Tail nodes of the same
    /// history that end earlier (a token-wise prefix of this one) are superseded: the next request of the session
    /// starts from this one.
    pub fn commit_tail(
        &mut self,
        candidate: Candidate,
        tokens: &[i32],
        payload: NodePayload<N, B>,
        tail: B,
    ) -> Result<(), Reject> {
        self.commit_tail_keeping(candidate, tokens, payload, KeptTail { tail, keep_end: None })
    }

    /// `commit_tail` that leaves the tail node ending at `keep_end` tokens standing. The decode-end checkpoint of a
    /// request extends the same request's prompt-end checkpoint; when the client resends the history without the
    /// reply's reasoning, the next prompt shares only the prompt part, so the prompt-end node must survive (the next
    /// request's own tails supersede it as usual).
    pub fn commit_tail_keeping(
        &mut self,
        candidate: Candidate,
        tokens: &[i32],
        payload: NodePayload<N, B>,
        tail: KeptTail<B>,
    ) -> Result<(), Reject> {
        if candidate.tail_len == 0 {
            return Err(Reject::Mismatch);
        }
        self.insert(candidate, tokens, payload, Some(tail))
    }

    /// Tail nodes whose tokens are a strict prefix of `tokens` (the history this tail node continues).
    pub(in super::super) fn superseded_tails(&self, path: &[u64], tokens: &[i32], keep_end: Option<usize>) -> Vec<u64> {
        let g = self.cfg.block_tokens;
        let mut out = Vec::new();
        for (j, parent) in path.iter().enumerate() {
            let start = (j + 1) * g;
            for key in self.tails.get(parent).into_iter().flatten() {
                let Some(tail) = self.nodes.get(key).and_then(|n| n.tail.as_ref()) else {
                    continue;
                };
                let end = start + tail.tokens.len();
                if end < tokens.len() && Some(end) != keep_end && tokens[start..end] == *tail.tokens {
                    out.push(*key);
                }
            }
        }
        out
    }
}
