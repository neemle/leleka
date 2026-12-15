//! The checkpoint side of PrefixServe: after a published chunk, at the end of prefill and of decode (or deferred
//! until after the response) it plans, parks and admits a checkpoint; a failure costs the cache, never the request.

use super::{
    ByteSize, ChunkOutcome, Clock, Consider, Error, PendingTail, PrefixDevice, PrefixServe, PrefixStore, TailMode,
    admission_reading, budget,
};
use crate::prefix_cache::store::{Candidate, KeptTail, NodePayload};
use std::ops::ControlFlow;

/// Which kind of checkpoint position a verdict is about: a grid point, or a request-end tail of that many tokens.
enum Point {
    Grid(usize),
    Tail(usize),
}

impl<S: ByteSize, B: ByteSize> PrefixServe<S, B> {
    /// A chunk ending at `end` was published: the cells below `end` are this prompt's; maybe checkpoint there.
    /// An error means the checkpoint could not be built (the caller drops the cache, the request goes on).
    pub(in super::super::super) fn after_chunk<D: PrefixDevice<State = S, Block = B>>(
        &mut self,
        device: &mut D,
        prompt: &[i32],
        end: usize,
    ) -> Result<ChunkOutcome, Error> {
        // a long prefill can outlast a change of memory pressure: follow the governor between chunks, not only
        // between requests
        if let Some(governor) = self.memory.governor() {
            let directive = governor.directive(self.store.bytes() as u64);
            self.apply_shed(directive.prefix_budget, &governor);
        }
        if self.live.len() <= end {
            let have = self.live.len();
            self.live.extend_from_slice(&prompt[have..end]);
        }
        let candidate = match self.plan_chunk(device, prompt, end) {
            ControlFlow::Break(outcome) => return Ok(outcome),
            ControlFlow::Continue(candidate) => candidate,
        };
        self.park_chunk(device, candidate, prompt, end)
    }
    /// The checkpoint a grid point `end` may take: `Break` when there is nothing to build (not a grid point, exists,
    /// rejected, low memory).
    fn plan_chunk<D: PrefixDevice<State = S, Block = B>>(
        &mut self,
        device: &D,
        prompt: &[i32],
        end: usize,
    ) -> ControlFlow<ChunkOutcome, Candidate> {
        let g = self.block_tokens;
        let Some(req) = self.req.as_ref() else { return ControlFlow::Break(ChunkOutcome::Nothing) };
        let (limit, last_grid) = (req.limit, req.last_grid);
        self.note = None;
        if end == 0 || end.rem_euclid(g) != 0 || end > limit {
            return ControlFlow::Break(ChunkOutcome::Nothing);
        }
        let (est_state, est_block) = self.estimate_blocks(device);
        let verdict = self.timed(|store| store.consider(&prompt[..end], end == last_grid, est_state, est_block));
        let candidate = self.resolve(verdict, Point::Grid(end))?;
        let additional = (est_state + candidate.missing.len() * est_block) as u64;
        let available = admission_reading(&self.memory, device.available_memory(), additional, self.cfg.memory_floor);
        if !budget::admit_growth(available, additional, self.cfg.memory_floor) {
            self.store.abort(candidate);
            self.note = Some(format!(
                "grid point {end}: low memory, available {} MiB, additional {} MiB, floor {} MiB",
                available.map_or_else(|| "unknown".to_owned(), |b| (b >> 20).to_string()),
                additional >> 20,
                self.cfg.memory_floor >> 20
            ));
            return ControlFlow::Break(ChunkOutcome::LowMemory);
        }
        ControlFlow::Continue(candidate)
    }
    fn park_chunk<D: PrefixDevice<State = S, Block = B>>(
        &mut self,
        device: &mut D,
        candidate: Candidate,
        prompt: &[i32],
        end: usize,
    ) -> Result<ChunkOutcome, Error> {
        let started = self.clock.now();
        let (state, blocks) = self.park_missing(device, &candidate.missing, end as u64)?;
        self.seen_state_bytes = Some(state.byte_size());
        if let Some((_, block)) = blocks.first() {
            self.seen_block_bytes = Some(block.byte_size());
        }
        let new_blocks = blocks.len();
        let bytes = state.byte_size() + blocks.iter().map(|(_, b)| b.byte_size()).sum::<usize>();
        let park_ms = self.clock.since(started).as_secs_f64() * 1e3;
        self.store.commit(candidate, &prompt[..end], state, blocks).map_err(|_| Error::IdentityMismatch)?;
        self.park_ms_request += park_ms;
        self.admitted_request += 1;
        Ok(ChunkOutcome::Admitted { tokens: end, new_blocks, bytes, park_ms })
    }
    /// The cell state and the missing blocks of the session standing at `expected`, parked to host memory.
    fn park_missing<D: PrefixDevice<State = S, Block = B>>(
        &self,
        device: &mut D,
        missing: &[usize],
        expected: u64,
    ) -> Result<(S, Vec<(usize, B)>), Error> {
        let g = self.block_tokens;
        let state = device.park_state()?;
        if device.position()? != expected {
            return Err(Error::IdentityMismatch);
        }
        let mut blocks = Vec::with_capacity(missing.len());
        for &j in missing {
            blocks.push((j, device.park_block(j * g, g)?));
        }
        Ok((state, blocks))
    }
    /// The state and block sizes an admission is estimated with: what the last checkpoint measured, else the device's
    /// guess.
    fn estimate_blocks<D: PrefixDevice<State = S, Block = B>>(&self, device: &D) -> (usize, usize) {
        let (est_state, est_block) = device.estimate(self.block_tokens);
        (self.seen_state_bytes.unwrap_or(est_state), self.seen_block_bytes.unwrap_or(est_block))
    }
    /// Runs a store policy decision and charges its time to the request.
    fn timed<T>(&mut self, decide: impl FnOnce(&mut PrefixStore<S, B>) -> T) -> T {
        let considering = self.clock.now();
        let verdict = decide(&mut self.store);
        self.consider_ms_request += self.clock.since(considering).as_secs_f64() * 1e3;
        verdict
    }
    /// The candidate of an admitted verdict; `Break` carries the outcome (and the note) of every other verdict.
    fn resolve(&mut self, verdict: Consider, point: Point) -> ControlFlow<ChunkOutcome, Candidate> {
        match verdict {
            Consider::Exists => {
                if let Point::Tail(tokens) = point {
                    self.note = Some(format!("a checkpoint at {tokens} tokens exists already"));
                }
                ControlFlow::Break(ChunkOutcome::Exists)
            }
            Consider::Rejected(why) => {
                let stat = format!("(store {} MiB of {} MiB)", self.store.bytes() >> 20, self.configured_budget >> 20);
                self.note = Some(match point {
                    Point::Grid(end) => format!("grid point {end} rejected by the policy: {why:?} {stat}"),
                    Point::Tail(tokens) => format!("rejected by the policy at {tokens} tokens: {why:?} {stat}"),
                });
                ControlFlow::Break(ChunkOutcome::Rejected(why))
            }
            Consider::Admit(candidate) => ControlFlow::Continue(candidate),
        }
    }

    /// The end of the prompt's prefill: the session stands at `prompt.len() - 1`. With `TailMode::Prompt` or `Reply`,
    /// checkpoint
    /// there (a request-end checkpoint), unless that is a grid point.
    pub(in super::super::super) fn after_prefill<D: PrefixDevice<State = S, Block = B>>(
        &mut self,
        device: &mut D,
        prompt: &[i32],
    ) -> Result<ChunkOutcome, Error> {
        self.note = None;
        if self.cfg.tail == TailMode::Off || self.bypass || self.req.is_none() {
            self.note = Some(format!(
                "no tail checkpoint: tail {:?}, bypass {}, request {}",
                self.cfg.tail,
                self.bypass,
                self.req.is_some()
            ));
            return Ok(ChunkOutcome::Nothing);
        }
        let end = prompt.len().saturating_sub(1);
        self.admit_tail(device, &prompt[..end], None)
    }

    /// The end of the decode: the session stands at `consumed.len()` (the prompt and the committed reply), settled,
    /// with the draft
    /// ring in step. With `TailMode::Reply`, checkpoint there; the cells past the prompt are decode-produced.
    /// The reason the last checkpoint attempt was not taken, with the numbers; read once.
    pub(in super::super::super) fn take_note(&mut self) -> Option<String> {
        self.note.take()
    }

    pub(in super::super::super) fn after_decode<D: PrefixDevice<State = S, Block = B>>(
        &mut self,
        device: &mut D,
        consumed: &[i32],
    ) -> Result<ChunkOutcome, Error> {
        self.note = None;
        if self.cfg.tail != TailMode::Reply || self.bypass || self.req.is_none() {
            return Ok(ChunkOutcome::Nothing);
        }
        // the prompt-end checkpoint of this request stays: a client that resends the history without the reasoning
        // of the reply continues from the prompt, not from the decode end
        let keep = self.req.as_ref().map(|r| r.limit);
        if self.cfg.defer_decode_tail {
            self.pending_tail = Some(PendingTail { consumed: consumed.to_vec(), keep });
            return Ok(ChunkOutcome::Deferred);
        }
        self.take_decode_tail(device, consumed, keep)
    }

    /// A request left its end-of-decode checkpoint for `after_response`.
    pub(in super::super::super) fn has_deferred_tail(&self) -> bool {
        self.pending_tail.is_some()
    }

    /// After the response of the request that deferred its end-of-decode checkpoint: take it now. The session stands
    /// where the decode left it (nothing ran on the device since), so this is the checkpoint `after_decode` would
    /// have taken. `None`: nothing was deferred.
    pub(in super::super::super) fn after_response<D: PrefixDevice<State = S, Block = B>>(
        &mut self,
        device: &mut D,
    ) -> Result<Option<ChunkOutcome>, Error> {
        let Some(PendingTail { consumed, keep }) = self.pending_tail.take() else { return Ok(None) };
        self.note = None;
        self.take_decode_tail(device, &consumed, keep).map(Some)
    }

    fn take_decode_tail<D: PrefixDevice<State = S, Block = B>>(
        &mut self,
        device: &mut D,
        consumed: &[i32],
        keep: Option<usize>,
    ) -> Result<ChunkOutcome, Error> {
        let outcome = self.admit_tail(device, consumed, keep)?;
        if matches!(outcome, ChunkOutcome::Admitted { .. } | ChunkOutcome::Exists) {
            // the buffer holds exactly these cells, and the node has a copy of them
            self.live.clear();
            self.live.extend_from_slice(consumed);
        }
        Ok(outcome)
    }

    pub(in super::super) fn admit_tail<D: PrefixDevice<State = S, Block = B>>(
        &mut self,
        device: &mut D,
        tokens: &[i32],
        keep_end: Option<usize>,
    ) -> Result<ChunkOutcome, Error> {
        let g = self.block_tokens;
        // a grid point is a pure checkpoint of its own (and a node below one block has no blocks to hang on)
        let position = device.position()?;
        if tokens.len() <= g || tokens.len().rem_euclid(g) == 0 || position != tokens.len() as u64 {
            self.note = Some(format!(
                "not a tail position: {} tokens, grid {g}, the session stands at {position}",
                tokens.len()
            ));
            return Ok(ChunkOutcome::Nothing);
        }
        let candidate = match self.plan_tail(device, tokens) {
            ControlFlow::Break(outcome) => return Ok(outcome),
            ControlFlow::Continue(candidate) => candidate,
        };
        self.park_tail_checkpoint(device, candidate, (tokens, keep_end))
    }
    /// The request-end checkpoint a tail may take: `Break` when there is nothing to build.
    fn plan_tail<D: PrefixDevice<State = S, Block = B>>(
        &mut self,
        device: &D,
        tokens: &[i32],
    ) -> ControlFlow<ChunkOutcome, Candidate> {
        let (est_state, est_block) = self.estimate_blocks(device);
        let verdict = self.timed(|store| store.consider_tail(tokens, true, est_state, est_block));
        let candidate = self.resolve(verdict, Point::Tail(tokens.len()))?;
        let additional = (est_state + candidate.missing.len() * est_block + est_block) as u64;
        let available = admission_reading(&self.memory, device.available_memory(), additional, self.cfg.memory_floor);
        let missing = candidate.missing.len();
        if !budget::admit_growth(available, additional, self.cfg.memory_floor) {
            self.store.abort(candidate);
            self.note = Some(format!(
                "low memory at {} tokens: available {} MiB, additional {} MiB (state {} + {} new blocks of {} MiB + \
                 the tail), floor {} MiB",
                tokens.len(),
                available.map_or_else(|| "unknown".to_owned(), |b| (b >> 20).to_string()),
                additional >> 20,
                est_state >> 20,
                missing,
                est_block >> 20,
                self.cfg.memory_floor >> 20
            ));
            return ControlFlow::Break(ChunkOutcome::LowMemory);
        }
        ControlFlow::Continue(candidate)
    }
    fn park_tail_checkpoint<D: PrefixDevice<State = S, Block = B>>(
        &mut self,
        device: &mut D,
        candidate: Candidate,
        (tokens, keep_end): (&[i32], Option<usize>),
    ) -> Result<ChunkOutcome, Error> {
        let g = self.block_tokens;
        let started = self.clock.now();
        let (state, blocks) = self.park_missing(device, &candidate.missing, tokens.len() as u64)?;
        let full = tokens.len() / g;
        let tail = device.park_tail(full * g, tokens.len() - full * g)?;
        self.seen_state_bytes = Some(state.byte_size());
        let new_blocks = blocks.len();
        let bytes = state.byte_size() + tail.byte_size() + blocks.iter().map(|(_, b)| b.byte_size()).sum::<usize>();
        let park_ms = self.clock.since(started).as_secs_f64() * 1e3;
        self.store
            .commit_tail_keeping(candidate, tokens, NodePayload { state, blocks }, KeptTail { tail, keep_end })
            .map_err(|_| Error::IdentityMismatch)?;
        self.park_ms_request += park_ms;
        self.admitted_request += 1;
        Ok(ChunkOutcome::Admitted { tokens: tokens.len(), new_blocks, bytes, park_ms })
    }

    /// The request is over. `completed` is false when the owners are lost (the checkpoints and the live claim go);
    /// a cancelled request is completed: its chunks kept the live claim honest.
    pub(in super::super::super) fn finish(&mut self, completed: bool) {
        self.req = None;
        if !completed {
            self.invalidate();
        }
    }

    /// Admissions of the request just served and the time spent parking them.
    pub(in super::super::super) fn request_parking(&self) -> (u64, f64, f64) {
        (self.admitted_request, self.park_ms_request, self.consider_ms_request)
    }

    /// The metrics line.
    /// Drop the sessions nobody used for the retention time (called from the idle loop); returns how many nodes went.
    pub(in super::super::super) fn expire_idle(&mut self) -> usize {
        self.store.set_now(self.wall_ms());
        self.store.expire()
    }

    pub(in super::super::super) fn describe(&self) -> String {
        let s = self.store.stats();
        format!(
            "prefix stats: nodes={} blocks={} used_mib={} budget_mib={} requests={} hits={} shared_hits={} \
             misses={} reused_tokens={} prompt_tokens={} admitted={} rejected={} evicted={} expired={} \
             already_cached={} live_tokens={}",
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
