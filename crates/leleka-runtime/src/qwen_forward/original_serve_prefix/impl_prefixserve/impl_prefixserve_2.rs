//! Moved out of the parent module by STRA-338: impl PrefixServe.

#[allow(unused_imports)]
use super::*;



impl<S: ByteSize, B: ByteSize> PrefixServe<S, B> {
    /// `identity`: whatever makes two runtimes' caches interchangeable (model digest, KV format...), hashed with the
    /// block size into the summary's namespace.
    #[cfg(test)]
    pub(in super::super::super) fn new(cfg: PrefixConfig, capacity: usize, budget_bytes: u64, identity: &str) -> Self {
        Self::with_clock(cfg, capacity, budget_bytes, identity, AnyClock::System)
    }

    /// [`Self::new`] with the clock of the retention scale and the phase timers.
    pub(in super::super::super) fn with_clock(
        cfg: PrefixConfig,
        capacity: usize,
        budget_bytes: u64,
        identity: &str,
        clock: AnyClock,
    ) -> Self {
        let block_tokens = cfg.resolved_block(capacity);
        let namespace = fingerprint(&format!("{identity}|block={block_tokens}|chain={}", crate::prefix_cache::CHAIN_VERSION));
        let store = PrefixStore::new(StoreConfig {
            block_tokens,
            budget_bytes: usize::try_from(budget_bytes).unwrap_or(usize::MAX),
            max_nodes: cfg.max_nodes,
            policy: cfg.policy.clone(),
        });
        Self {
            cfg,
            block_tokens,
            namespace,
            store,
            live: Vec::new(),
            req: None,
            seen_state_bytes: None,
            seen_block_bytes: None,
            park_ms_request: 0.0,
            consider_ms_request: 0.0,
            admitted_request: 0,
            bypass: false,
            last_match_us: 0.0,
            last_import_split: (0.0, 0.0),
            configured_budget: usize::try_from(budget_bytes).unwrap_or(usize::MAX),
            shed: false,
            note: None,
            epoch: clock.now(),
            clock,
        }
    }

    /// Milliseconds since this cache was built, on its clock (the store's wall-time scale for session retention).
    pub(in super::super::super) fn wall_ms(&self) -> u64 {
        self.clock.since(self.epoch).as_millis() as u64
    }

    /// Apply the memory governor's shed directive (`Governor::directive`): `Some(bytes)` evicts down to that budget (lowest
    /// expected-value-per-byte first), `None` restores the configured one after a shed. Returns the bytes evicted.
    pub(in super::super::super) fn apply_shed(&mut self, target: Option<u64>, governor: &leleka_memory::Governor) -> usize {
        match target {
            Some(bytes) => {
                let bytes = usize::try_from(bytes).unwrap_or(usize::MAX).min(self.configured_budget);
                if bytes >= self.store.config().budget_bytes {
                    return 0;
                }
                let before = self.store.bytes();
                self.store.set_budget(bytes);
                self.shed = true;
                let freed = before.saturating_sub(self.store.bytes());
                governor.note_evicted(freed as u64);
                if freed > 0 {
                    // the freed blocks sit in the allocator's arenas until they are returned: without this the shed would not move MemAvailable
                    leleka_memory::heap::trim();
                }
                freed
            }
            None => {
                if self.shed {
                    self.store.set_budget(self.configured_budget);
                    self.shed = false;
                }
                0
            }
        }
    }


    /// (import, draft re-anchoring) milliseconds of the last hit.
    pub(in super::super::super) fn last_import_split(&self) -> (f64, f64) {
        self.last_import_split
    }

    /// Microseconds the last lookup took (also on a miss).
    pub(in super::super::super) fn last_match_us(&self) -> f64 {
        self.last_match_us
    }

    /// While set, requests read their whole prompt from 0 on the grid and leave the store alone.
    pub(in super::super::super) fn set_bypass(&mut self, bypass: bool) {
        self.bypass = bypass;
    }

    pub(in super::super::super) fn block_tokens(&self) -> usize {
        self.block_tokens
    }
    pub(in super::super::super) fn namespace(&self) -> u64 {
        self.namespace
    }
    pub(in super::super::super) fn stats(&self) -> &Stats {
        self.store.stats()
    }
    pub(in super::super::super) fn bytes(&self) -> usize {
        self.store.bytes()
    }
    pub(in super::super::super) fn budget_bytes(&self) -> usize {
        self.store.config().budget_bytes
    }
    pub(in super::super::super) fn node_count(&self) -> usize {
        self.store.node_count()
    }
    pub(in super::super::super) fn block_count(&self) -> usize {
        self.store.block_count()
    }
    pub(in super::super::super) fn live_tokens(&self) -> usize {
        self.live.len()
    }
    pub(in super::super::super) fn summary(&self, max_heads: usize) -> PrefixSummary {
        PrefixSummary::build(&self.store, self.namespace, max_heads)
    }
    /// The `prefix_match` query: how much of a prompt (given as its chain) is cached.
    pub(in super::super::super) fn prefix_match(&self, chain: &[u64]) -> PrefixMatch {
        PrefixMatch {
            namespace: crate::prefix_cache::summary::hex(self.namespace),
            block_tokens: self.block_tokens as u32,
            cached_tokens: self.store.prefix_match(chain) as u32,
        }
    }
    #[cfg(test)]
    pub(in super::super::super) fn store(&self) -> &PrefixStore<S, B> {
        &self.store
    }

    /// The device state is unknown or gone: drop every checkpoint and the live claim.
    pub(in super::super::super) fn invalidate(&mut self) {
        self.store.clear();
        self.live.clear();
        self.req = None;
    }

    /// Head of a request: install the deepest checkpoint that is a prefix of `prompt`, if any (`None` = read from 0;
    /// the caller resets the owners). An error leaves the owners in an unknown place; the caller drops the cache.
    pub(in super::super::super) fn begin<D: PrefixDevice<State = S, Block = B>>(
        &mut self,
        device: &mut D,
        prompt: &[i32],
    ) -> Result<Option<Start>, Error> {
        let g = self.block_tokens;
        self.park_ms_request = 0.0;
        self.consider_ms_request = 0.0;
        self.admitted_request = 0;
        if self.bypass {
            self.req = None;
            return Ok(None);
        }
        self.store.tick_at(prompt.len(), self.wall_ms());
        let limit = prompt.len().saturating_sub(1);
        self.req = Some(Req { limit, last_grid: limit / g * g });
        let lookup = self.clock.now();
        let found = self.store.longest_match(prompt, limit);
        let match_us = self.clock.since(lookup).as_secs_f64() * 1e6;
        let Some(hit) = found else {
            self.store.record_miss();
            self.last_match_us = match_us;
            // the caller resets the owners to the empty prompt, which also rewrites the first index row: no cell of the
            // buffer is claimed any more, even if the request is cancelled before its first chunk
            self.live.clear();
            return Ok(None);
        };
        // Cells of the positional buffer that already hold this prefix. A request that extends everything the buffer
        // holds is the session's own continuation (no copy needed beyond what the buffer lacks); one that leaves it
        // somewhere inside came after another session. Whether the HIT is shared evidence is a different question: it is
        // when histories fork below the node (`is_branch_point`), whichever session ran last.
        let common_full = lcp(&self.live, &prompt[..limit]);
        let continuation = !self.live.is_empty() && common_full == self.live.len();
        let switched = !continuation;
        let branch = self.store.is_branch_point(hit.key);
        let common = common_full.min(hit.tokens);
        let copy = common < hit.tokens;
        let started = self.clock.now();
        let full = hit.tokens / g;
        let first_block = (common / g).min(full);
        let mut blocks = if copy { self.store.blocks_from(hit.key, first_block).ok_or(Error::IdentityMismatch)? } else { Vec::new() };
        if copy {
            // a request-end checkpoint also carries the cells after its last full block
            if let Some((tail, _, _)) = self.store.tail_of(hit.key) {
                blocks.push((full, tail));
            }
        }
        let state = self.store.node_payload(hit.key).ok_or(Error::IdentityMismatch)?;
        // the import overwrites every cell from the first named block on
        self.live.truncate(if blocks.is_empty() { common } else { first_block * g });
        device.import(state, &blocks)?;
        let imported_ms = self.clock.since(started).as_secs_f64() * 1e3;
        device.restore_draft(state, hit.tokens)?;
        let copied_tokens: usize = blocks.iter().map(|(j, _)| if *j < full { g } else { hit.tokens - full * g }).sum();
        let import_ms = self.clock.since(started).as_secs_f64() * 1e3;
        self.last_import_split = (imported_ms, import_ms - imported_ms);
        self.live.clear();
        self.live.extend_from_slice(&prompt[..hit.tokens]);
        self.last_match_us = match_us;
        self.store.record_hit_as(&hit, branch);
        Ok(Some(Start { resume: hit.tokens, switched, branch, copied_tokens, import_ms, match_us }))
    }

    /// The prefill is about to write the cells from `first` on.
    pub(in super::super::super) fn before_chunk(&mut self, first: usize) {
        self.live.truncate(first);
    }
}
