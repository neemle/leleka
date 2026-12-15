//! The store side of PrefixServe: construction over a namespace and clock, shedding to the memory governor's
//! directive, bypass mode, and read-only accessors (bytes, budget, nodes, blocks, summary, `prefix_match`).

#[cfg(test)]
use super::Stats;
use super::{
    AnyClock, ByteSize, Clock, Error, PrefixConfig, PrefixDevice, PrefixMatch, PrefixServe, PrefixStore, PrefixSummary,
    Req, Start, Stopwatch, StoreConfig, fingerprint, lcp,
};
use crate::prefix_cache::store::Match;

/// Where a prefix hit lands in the positional buffer.
struct ImportPlan {
    /// Cells the buffer already holds for this hit.
    common: usize,
    /// Whether blocks are copied back from host memory.
    copy: bool,
    switched: bool,
    branch: bool,
    full: usize,
    first_block: usize,
}

impl<S: ByteSize, B: ByteSize> PrefixServe<S, B> {
    /// `identity`: whatever makes two runtimes' caches interchangeable (model digest, KV format...), hashed with the
    /// block size into the summary's namespace.
    pub(in super::super::super) fn new(cfg: PrefixConfig, capacity: usize, budget_bytes: u64, identity: &str) -> Self {
        let block_tokens = cfg.resolved_block(capacity);
        let namespace =
            fingerprint(&format!("{identity}|block={block_tokens}|chain={}", crate::prefix_cache::CHAIN_VERSION));
        let store = Self::new_store(&cfg, block_tokens, budget_bytes);
        Self {
            cfg,
            memory: leleka_memory::MemoryServices::new(),
            block_tokens,
            namespace,
            store,
            live: Vec::new(),
            req: None,
            pending_tail: None,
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
            clock: Stopwatch::start(AnyClock::System),
        }
    }
    fn new_store(cfg: &PrefixConfig, block_tokens: usize, budget_bytes: u64) -> PrefixStore<S, B> {
        PrefixStore::new(StoreConfig {
            block_tokens,
            budget_bytes: usize::try_from(budget_bytes).unwrap_or(usize::MAX),
            max_nodes: cfg.max_nodes,
            policy: cfg.policy.clone(),
        })
    }

    /// The same cache on another clock: the retention scale and the phase timers follow it from now on.
    pub(in super::super::super) fn with_clock(mut self, clock: AnyClock) -> Self {
        self.clock = Stopwatch::start(clock);
        self
    }

    /// The same cache under the memory services of the engine: its governor's directives shed it and its relief
    /// re-judges a refused checkpoint.
    pub(in super::super::super) fn with_memory(mut self, memory: leleka_memory::MemoryServices) -> Self {
        self.memory = memory;
        self
    }

    /// Milliseconds since this cache was built, on its clock (the store's wall-time scale for session retention).
    pub(in super::super::super) fn wall_ms(&self) -> u64 {
        self.clock.elapsed_ms()
    }

    /// Apply the memory governor's shed directive (`Governor::directive`): `Some(bytes)` evicts down to that budget
    /// (lowest
    /// expected-value-per-byte first), `None` restores the configured one after a shed. Returns the bytes evicted.
    pub(in super::super::super) fn apply_shed(
        &mut self,
        target: Option<u64>,
        governor: &leleka_memory::Governor,
    ) -> usize {
        match target {
            Some(bytes) => self.shed_to(bytes, governor),
            None => {
                if self.shed {
                    self.store.set_budget(self.configured_budget);
                    self.shed = false;
                }
                0
            }
        }
    }
    fn shed_to(&mut self, bytes: u64, governor: &leleka_memory::Governor) -> usize {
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
            // the freed blocks sit in the allocator's arenas until they are returned: without this the shed would
            // not move MemAvailable
            leleka_memory_os::heap::trim();
        }
        freed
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
    #[cfg(test)]
    pub(in super::super::super) fn stats(&self) -> &Stats {
        self.store.stats()
    }
    pub(in super::super::super) fn bytes(&self) -> usize {
        self.store.bytes()
    }
    pub(in super::super::super) fn budget_bytes(&self) -> usize {
        self.store.config().budget_bytes
    }
    #[cfg(test)]
    pub(in super::super::super) fn node_count(&self) -> usize {
        self.store.node_count()
    }
    #[cfg(test)]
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
        self.pending_tail = None;
    }

    /// Head of a request: install the deepest checkpoint that is a prefix of `prompt`, if any (`None` = read from 0;
    /// the caller resets the owners). An error leaves the owners in an unknown place; the caller drops the cache.
    pub(in super::super::super) fn begin<D: PrefixDevice<State = S, Block = B>>(
        &mut self,
        device: &mut D,
        prompt: &[i32],
    ) -> Result<Option<Start>, Error> {
        let g = self.block_tokens;
        self.start_request_counters();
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
        self.import_hit(device, prompt, (hit, limit), match_us)
    }
    /// A new request: its counters start at zero, and a checkpoint the last request deferred and nobody took is
    /// dropped (it names a device state that is gone).
    fn start_request_counters(&mut self) {
        self.pending_tail = None;
        self.park_ms_request = 0.0;
        self.consider_ms_request = 0.0;
        self.admitted_request = 0;
    }
    /// Where a hit lands in the positional buffer: how much of it the buffer already holds and what is copied back.
    fn import_plan(&self, hit: &Match, head: &[i32]) -> ImportPlan {
        let g = self.block_tokens;
        // Cells of the positional buffer that already hold this prefix. A request that extends everything the
        // buffer holds is the session's own continuation (no copy needed beyond what the buffer lacks); one that
        // leaves it somewhere inside came after another session. Whether the HIT is shared evidence is a different
        // question: it is when histories fork below the node (`is_branch_point`), whichever session ran last.
        let common_full = lcp(&self.live, head);
        let continuation = !self.live.is_empty() && common_full == self.live.len();
        let branch = self.store.is_branch_point(hit.key);
        let common = common_full.min(hit.tokens);
        let full = hit.tokens / g;
        ImportPlan {
            common,
            copy: common < hit.tokens,
            switched: !continuation,
            branch,
            full,
            first_block: (common / g).min(full),
        }
    }
    fn import_hit<D: PrefixDevice<State = S, Block = B>>(
        &mut self,
        device: &mut D,
        prompt: &[i32],
        (hit, limit): (Match, usize),
        match_us: f64,
    ) -> Result<Option<Start>, Error> {
        let plan = self.import_plan(&hit, &prompt[..limit]);
        let started = self.clock.now();
        let (imported_ms, copied_tokens) = self.install_hit(device, &hit, &plan, started)?;
        let import_ms = self.clock.since(started).as_secs_f64() * 1e3;
        self.last_import_split = (imported_ms, import_ms - imported_ms);
        self.live.clear();
        self.live.extend_from_slice(&prompt[..hit.tokens]);
        self.last_match_us = match_us;
        self.store.record_hit_as(&hit, plan.branch);
        Ok(Some(Start {
            resume: hit.tokens,
            switched: plan.switched,
            branch: plan.branch,
            copied_tokens,
            import_ms,
            match_us,
        }))
    }
    /// Writes the hit's cells back to the device; returns the import milliseconds and the copied token count.
    fn install_hit<D: PrefixDevice<State = S, Block = B>>(
        &mut self,
        device: &mut D,
        hit: &Match,
        plan: &ImportPlan,
        started: std::time::Instant,
    ) -> Result<(f64, usize), Error> {
        let g = self.block_tokens;
        let mut blocks = if plan.copy {
            self.store.blocks_from(hit.key, plan.first_block).ok_or(Error::IdentityMismatch)?
        } else {
            Vec::new()
        };
        if plan.copy {
            // a request-end checkpoint also carries the cells after its last full block
            if let Some((tail, _, _)) = self.store.tail_of(hit.key) {
                blocks.push((plan.full, tail));
            }
        }
        let state = self.store.node_payload(hit.key).ok_or(Error::IdentityMismatch)?;
        // the import overwrites every cell from the first named block on
        self.live.truncate(if blocks.is_empty() { plan.common } else { plan.first_block * g });
        device.import(state, &blocks)?;
        let imported_ms = self.clock.since(started).as_secs_f64() * 1e3;
        device.restore_draft(state, hit.tokens)?;
        let copied_tokens =
            blocks.iter().map(|(j, _)| if *j < plan.full { g } else { hit.tokens - plan.full * g }).sum();
        Ok((imported_ms, copied_tokens))
    }

    /// The prefill is about to write the cells from `first` on.
    pub(in super::super::super) fn before_chunk(&mut self, first: usize) {
        self.live.truncate(first);
    }
}
