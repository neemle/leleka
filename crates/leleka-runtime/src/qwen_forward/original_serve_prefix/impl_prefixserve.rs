//! Moved out of the parent module by STRA-338: impl PrefixServe.

#[allow(unused_imports)]
use super::*;


impl<S: ByteSize, B: ByteSize> PrefixServe<S, B> {
    /// `identity`: whatever makes two runtimes' caches interchangeable (model digest, KV format...), hashed with the
    /// block size into the summary's namespace.
    pub(in super::super) fn new(cfg: PrefixConfig, capacity: usize, budget_bytes: u64, identity: &str) -> Self {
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
        }
    }

    /// Apply the memory governor's shed directive (`Governor::directive`): `Some(bytes)` evicts down to that budget (lowest
    /// expected-value-per-byte first), `None` restores the configured one after a shed. Returns the bytes evicted.
    pub(in super::super) fn apply_shed(&mut self, target: Option<u64>, governor: &leleka_memory::Governor) -> usize {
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
    pub(in super::super) fn last_import_split(&self) -> (f64, f64) {
        self.last_import_split
    }

    /// Microseconds the last lookup took (also on a miss).
    pub(in super::super) fn last_match_us(&self) -> f64 {
        self.last_match_us
    }

    /// While set, requests read their whole prompt from 0 on the grid and leave the store alone.
    pub(in super::super) fn set_bypass(&mut self, bypass: bool) {
        self.bypass = bypass;
    }

    pub(in super::super) fn block_tokens(&self) -> usize {
        self.block_tokens
    }
    pub(in super::super) fn namespace(&self) -> u64 {
        self.namespace
    }
    pub(in super::super) fn stats(&self) -> &Stats {
        self.store.stats()
    }
    pub(in super::super) fn bytes(&self) -> usize {
        self.store.bytes()
    }
    pub(in super::super) fn budget_bytes(&self) -> usize {
        self.store.config().budget_bytes
    }
    pub(in super::super) fn node_count(&self) -> usize {
        self.store.node_count()
    }
    pub(in super::super) fn block_count(&self) -> usize {
        self.store.block_count()
    }
    pub(in super::super) fn live_tokens(&self) -> usize {
        self.live.len()
    }
    pub(in super::super) fn summary(&self, max_heads: usize) -> PrefixSummary {
        PrefixSummary::build(&self.store, self.namespace, max_heads)
    }
    /// The `prefix_match` query: how much of a prompt (given as its chain) is cached.
    pub(in super::super) fn prefix_match(&self, chain: &[u64]) -> PrefixMatch {
        PrefixMatch {
            namespace: crate::prefix_cache::summary::hex(self.namespace),
            block_tokens: self.block_tokens as u32,
            cached_tokens: self.store.prefix_match(chain) as u32,
        }
    }
    #[cfg(test)]
    pub(in super::super) fn store(&self) -> &PrefixStore<S, B> {
        &self.store
    }

    /// The device state is unknown or gone: drop every checkpoint and the live claim.
    pub(in super::super) fn invalidate(&mut self) {
        self.store.clear();
        self.live.clear();
        self.req = None;
    }

    /// Head of a request: install the deepest checkpoint that is a prefix of `prompt`, if any (`None` = read from 0;
    /// the caller resets the owners). An error leaves the owners in an unknown place; the caller drops the cache.
    pub(in super::super) fn begin<D: PrefixDevice<State = S, Block = B>>(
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
        self.store.tick_at(prompt.len(), wall_ms());
        let limit = prompt.len().saturating_sub(1);
        self.req = Some(Req { limit, last_grid: limit / g * g });
        let lookup = Instant::now();
        let found = self.store.longest_match(prompt, limit);
        let match_us = lookup.elapsed().as_secs_f64() * 1e6;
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
        let started = Instant::now();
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
        let imported_ms = started.elapsed().as_secs_f64() * 1e3;
        device.restore_draft(state, hit.tokens)?;
        let copied_tokens: usize = blocks.iter().map(|(j, _)| if *j < full { g } else { hit.tokens - full * g }).sum();
        let import_ms = started.elapsed().as_secs_f64() * 1e3;
        self.last_import_split = (imported_ms, import_ms - imported_ms);
        self.live.clear();
        self.live.extend_from_slice(&prompt[..hit.tokens]);
        self.last_match_us = match_us;
        self.store.record_hit_as(&hit, branch);
        Ok(Some(Start { resume: hit.tokens, switched, branch, copied_tokens, import_ms, match_us }))
    }

    /// The prefill is about to write the cells from `first` on.
    pub(in super::super) fn before_chunk(&mut self, first: usize) {
        self.live.truncate(first);
    }

    /// A chunk ending at `end` was published: the cells below `end` are this prompt's; maybe checkpoint there.
    /// An error means the checkpoint could not be built (the caller drops the cache, the request goes on).
    pub(in super::super) fn after_chunk<D: PrefixDevice<State = S, Block = B>>(
        &mut self,
        device: &mut D,
        prompt: &[i32],
        end: usize,
    ) -> Result<ChunkOutcome, Error> {
        let g = self.block_tokens;
        // a long prefill can outlast a change of memory pressure: follow the governor between chunks, not only between requests
        if let Some(governor) = leleka_memory::Governor::global() {
            let directive = governor.directive(self.store.bytes() as u64);
            self.apply_shed(directive.prefix_budget, governor);
        }
        if self.live.len() <= end {
            let have = self.live.len();
            self.live.extend_from_slice(&prompt[have..end]);
        }
        let Some(req) = self.req.as_ref() else { return Ok(ChunkOutcome::Nothing) };
        self.note = None;
        if end == 0 || end % g != 0 || end > req.limit {
            return Ok(ChunkOutcome::Nothing);
        }
        let frontier = end == req.last_grid;
        let (est_state, est_block) = device.estimate(g);
        let est_state = self.seen_state_bytes.unwrap_or(est_state);
        let est_block = self.seen_block_bytes.unwrap_or(est_block);
        let considering = Instant::now();
        let verdict = self.store.consider(&prompt[..end], frontier, est_state, est_block);
        self.consider_ms_request += considering.elapsed().as_secs_f64() * 1e3;
        let candidate = match verdict {
            Consider::Exists => return Ok(ChunkOutcome::Exists),
            Consider::Rejected(why) => {
                self.note = Some(format!("grid point {end} rejected by the policy: {why:?} (store {} MiB of {} MiB)", self.store.bytes() >> 20, self.configured_budget >> 20));
                return Ok(ChunkOutcome::Rejected(why));
            }
            Consider::Admit(candidate) => candidate,
        };
        let additional = (est_state + candidate.missing.len() * est_block) as u64;
        let available = admission_reading(device.available_memory(), additional, self.cfg.memory_floor);
        if !budget::admit_growth(available, additional, self.cfg.memory_floor) {
            self.store.abort(candidate);
            self.note = Some(format!(
                "grid point {end}: low memory, available {} MiB, additional {} MiB, floor {} MiB",
                available.map_or_else(|| "unknown".to_owned(), |b| (b >> 20).to_string()),
                additional >> 20,
                self.cfg.memory_floor >> 20
            ));
            return Ok(ChunkOutcome::LowMemory);
        }
        let started = Instant::now();
        let state = device.park_state()?;
        if device.position()? != end as u64 {
            return Err(Error::IdentityMismatch);
        }
        let mut blocks = Vec::with_capacity(candidate.missing.len());
        for &j in &candidate.missing {
            blocks.push((j, device.park_block(j * g, g)?));
        }
        self.seen_state_bytes = Some(state.byte_size());
        if let Some((_, block)) = blocks.first() {
            self.seen_block_bytes = Some(block.byte_size());
        }
        let new_blocks = blocks.len();
        let bytes = state.byte_size() + blocks.iter().map(|(_, b)| b.byte_size()).sum::<usize>();
        let park_ms = started.elapsed().as_secs_f64() * 1e3;
        self.store.commit(candidate, &prompt[..end], state, blocks).map_err(|_| Error::IdentityMismatch)?;
        self.park_ms_request += park_ms;
        self.admitted_request += 1;
        Ok(ChunkOutcome::Admitted { tokens: end, new_blocks, bytes, park_ms })
    }

    /// The end of the prompt's prefill: the session stands at `prompt.len() - 1`. With `TailMode::Prompt` or `Reply`, checkpoint
    /// there (a request-end checkpoint), unless that is a grid point.
    pub(in super::super) fn after_prefill<D: PrefixDevice<State = S, Block = B>>(&mut self, device: &mut D, prompt: &[i32]) -> Result<ChunkOutcome, Error> {
        self.note = None;
        if self.cfg.tail == TailMode::Off || self.bypass || self.req.is_none() {
            self.note = Some(format!("no tail checkpoint: tail {:?}, bypass {}, request {}", self.cfg.tail, self.bypass, self.req.is_some()));
            return Ok(ChunkOutcome::Nothing);
        }
        let end = prompt.len().saturating_sub(1);
        self.admit_tail(device, &prompt[..end], None)
    }

    /// The end of the decode: the session stands at `consumed.len()` (the prompt and the committed reply), settled, with the draft
    /// ring in step. With `TailMode::Reply`, checkpoint there; the cells past the prompt are decode-produced.
    /// The reason the last checkpoint attempt was not taken, with the numbers; read once.
    pub(in super::super) fn take_note(&mut self) -> Option<String> {
        self.note.take()
    }

    pub(in super::super) fn after_decode<D: PrefixDevice<State = S, Block = B>>(&mut self, device: &mut D, consumed: &[i32]) -> Result<ChunkOutcome, Error> {
        self.note = None;
        if self.cfg.tail != TailMode::Reply || self.bypass || self.req.is_none() {
            return Ok(ChunkOutcome::Nothing);
        }
        // the prompt-end checkpoint of this request stays: a client that resends the history without the reasoning of the reply
        // continues from the prompt, not from the decode end
        let keep = self.req.as_ref().map(|r| r.limit);
        let outcome = self.admit_tail(device, consumed, keep)?;
        if matches!(outcome, ChunkOutcome::Admitted { .. } | ChunkOutcome::Exists) {
            // the buffer holds exactly these cells, and the node has a copy of them
            self.live.clear();
            self.live.extend_from_slice(consumed);
        }
        Ok(outcome)
    }

    pub(super) fn admit_tail<D: PrefixDevice<State = S, Block = B>>(&mut self, device: &mut D, tokens: &[i32], keep_end: Option<usize>) -> Result<ChunkOutcome, Error> {
        let g = self.block_tokens;
        // a grid point is a pure checkpoint of its own (and a node below one block has no blocks to hang on)
        let position = device.position()?;
        if tokens.len() <= g || tokens.len() % g == 0 || position != tokens.len() as u64 {
            self.note = Some(format!("not a tail position: {} tokens, grid {g}, the session stands at {position}", tokens.len()));
            return Ok(ChunkOutcome::Nothing);
        }
        let (est_state, est_block) = device.estimate(g);
        let est_state = self.seen_state_bytes.unwrap_or(est_state);
        let est_block = self.seen_block_bytes.unwrap_or(est_block);
        let considering = Instant::now();
        let verdict = self.store.consider_tail(tokens, true, est_state, est_block);
        self.consider_ms_request += considering.elapsed().as_secs_f64() * 1e3;
        let candidate = match verdict {
            Consider::Exists => {
                self.note = Some(format!("a checkpoint at {} tokens exists already", tokens.len()));
                return Ok(ChunkOutcome::Exists);
            }
            Consider::Rejected(why) => {
                self.note = Some(format!("rejected by the policy at {} tokens: {why:?} (store {} MiB of {} MiB)", tokens.len(), self.store.bytes() >> 20, self.configured_budget >> 20));
                return Ok(ChunkOutcome::Rejected(why));
            }
            Consider::Admit(candidate) => candidate,
        };
        let additional = (est_state + candidate.missing.len() * est_block + est_block) as u64;
        let available = admission_reading(device.available_memory(), additional, self.cfg.memory_floor);
        let missing = candidate.missing.len();
        if !budget::admit_growth(available, additional, self.cfg.memory_floor) {
            self.store.abort(candidate);
            self.note = Some(format!(
                "low memory at {} tokens: available {} MiB, additional {} MiB (state {} + {} new blocks of {} MiB + the tail), floor {} MiB",
                tokens.len(),
                available.map_or_else(|| "unknown".to_owned(), |b| (b >> 20).to_string()),
                additional >> 20,
                est_state >> 20,
                missing,
                est_block >> 20,
                self.cfg.memory_floor >> 20
            ));
            return Ok(ChunkOutcome::LowMemory);
        }
        let started = Instant::now();
        let state = device.park_state()?;
        if device.position()? != tokens.len() as u64 {
            return Err(Error::IdentityMismatch);
        }
        let mut blocks = Vec::with_capacity(candidate.missing.len());
        for &j in &candidate.missing {
            blocks.push((j, device.park_block(j * g, g)?));
        }
        let full = tokens.len() / g;
        let tail = device.park_tail(full * g, tokens.len() - full * g)?;
        self.seen_state_bytes = Some(state.byte_size());
        let new_blocks = blocks.len();
        let bytes = state.byte_size() + tail.byte_size() + blocks.iter().map(|(_, b)| b.byte_size()).sum::<usize>();
        let park_ms = started.elapsed().as_secs_f64() * 1e3;
        self.store.commit_tail_keeping(candidate, tokens, state, blocks, tail, keep_end).map_err(|_| Error::IdentityMismatch)?;
        self.park_ms_request += park_ms;
        self.admitted_request += 1;
        Ok(ChunkOutcome::Admitted { tokens: tokens.len(), new_blocks, bytes, park_ms })
    }

    /// The request is over. `completed` is false when the owners are lost (the checkpoints and the live claim go);
    /// a cancelled request is completed: its chunks kept the live claim honest.
    pub(in super::super) fn finish(&mut self, completed: bool) {
        self.req = None;
        if !completed {
            self.invalidate();
        }
    }

    /// Admissions of the request just served and the time spent parking them.
    pub(in super::super) fn request_parking(&self) -> (u64, f64, f64) {
        (self.admitted_request, self.park_ms_request, self.consider_ms_request)
    }

    /// The metrics line.
    /// Drop the sessions nobody used for the retention time (called from the idle loop); returns how many nodes went.
    pub(in super::super) fn expire_idle(&mut self) -> usize {
        self.store.set_now(wall_ms());
        self.store.expire()
    }

    pub(in super::super) fn describe(&self) -> String {
        let s = self.store.stats();
        format!(
            "prefix stats: nodes={} blocks={} used_mib={} budget_mib={} requests={} hits={} shared_hits={} misses={} reused_tokens={} prompt_tokens={} admitted={} rejected={} evicted={} expired={} already_cached={} live_tokens={}",
            self.store.node_count(),
            self.store.block_count(),
            self.store.bytes() >> 20,
            self.store.config().budget_bytes >> 20,
            s.requests,
            s.hits,
            s.shared_hits,
            s.misses,
            s.reused_tokens,
            s.prompt_tokens,
            s.admitted,
            s.rejected + s.rejected_after_build,
            s.evicted,
            s.expired,
            s.already_cached,
            self.live.len()
        )
    }
}
