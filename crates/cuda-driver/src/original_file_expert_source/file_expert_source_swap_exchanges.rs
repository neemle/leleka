//! File expert source exchange arena: reserving it, staging swaps by copying outgoing cache slots into exchange
//! entries, and committing them once the cache fills are complete; also Drop and the Windows available_memory.

use super::{
    EXPERTS, Error, Exchange, N, NONE, OriginalExpertCache, OriginalFileExpertSource, OriginalSourceSwap, Result, abi,
    combine, vec_filled,
};

impl Drop for OriginalFileExpertSource<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
/// One staged swap: the exchange slot, the cache slot it is copied from and that slot's capacity.
type Candidate = (Exchange, crate::ffi::BufferHandle, usize);

impl OriginalFileExpertSource<'_> {
    pub fn reserve_exchanges(&mut self, n: usize) -> Result<()> {
        self.live()?;
        if n <= self.exchange_capacity {
            return Ok(());
        }
        if !self.staged.is_empty() || n == 0 {
            return Err(Error::InvalidSize);
        }
        let bytes = self.admit_exchanges(n)?;
        let guard = self.context.enter().inspect_err(|_| {
            self.failed = true;
            self.context.poison();
            self.context.retain_driver();
        })?;
        let operation = self.replace_exchange(bytes, n);
        let pop = guard.finish();
        let r = combine(operation, pop);
        if r.is_err() {
            self.failed = true;
            self.context.poison();
            self.context.retain_driver();
        }
        r
    }
    /// Host charge and bookkeeping room for an exchange arena of `n` experts; returns its byte size.
    fn admit_exchanges(&mut self, n: usize) -> Result<usize> {
        let bytes = n.checked_mul(self.maximum).ok_or(Error::InvalidSize)?;
        self.admit_extra(bytes)?;
        self.staged.try_reserve_exact(n.saturating_sub(self.staged.len())).map_err(|_| Error::HostAllocation)?;
        self.metadata_bytes()?;
        Ok(bytes)
    }
    /// Closes the old exchange arena (if any) and allocates one of `bytes` for `n` experts.
    fn replace_exchange(&mut self, bytes: usize, n: usize) -> Result<()> {
        let api = self.api.as_ref().ok_or(Error::ContextPoisoned)?;
        if let Some(old) = self.exchange.as_mut() {
            api.close(old)?;
        }
        self.exchange = None;
        self.exchange_capacity = 0;
        self.exchange = Some(api.exchange_allocate(bytes)?);
        self.exchange_capacity = n;
        Ok(())
    }
    /// Literal resident_stage_swaps: queue all actual evicted blobs on one real
    /// adaptive stream, drain once, then publish every override. No caller-float or
    /// bool completion certificate. Swaps beyond room are deferred as Original.
    pub fn stage_swaps(
        &mut self,
        cache: &OriginalExpertCache<'_>,
        swaps: &[OriginalSourceSwap],
        stream: &mut crate::OriginalGpuStream<'_>,
    ) -> Result<Vec<OriginalSourceSwap>> {
        self.check_swap_request(cache, stream)?;
        if !self.swaps_to_stage(swaps)? {
            return Self::copy_swaps(swaps);
        }
        let (mut kept, mut candidates) = self.prepare_swaps(swaps)?;
        self.select_swaps(cache, swaps, &mut kept, &mut candidates)?;
        if candidates.is_empty() {
            return Ok(kept);
        }
        self.copy_exchanges(&candidates, stream)?;
        self.live()?;
        for (x, _, _) in candidates {
            self.overrides[x.outgoing] = x.q;
            self.staged.push(x);
        }
        Ok(kept)
    }
    fn check_swap_request(&self, cache: &OriginalExpertCache<'_>, stream: &crate::OriginalGpuStream<'_>) -> Result<()> {
        self.live()?;
        cache.validate_file_source_context(self.context)?;
        stream.validate_context(self.context)
    }
    /// False when there is nothing to stage (not ready, or no swaps); an unpublished batch is an error.
    fn swaps_to_stage(&self, swaps: &[OriginalSourceSwap]) -> Result<bool> {
        if !self.ready || swaps.is_empty() {
            return Ok(false);
        }
        if !self.staged.is_empty() {
            return Err(Error::InvalidSize);
        }
        Ok(true)
    }
    fn copy_swaps(swaps: &[OriginalSourceSwap]) -> Result<Vec<OriginalSourceSwap>> {
        let mut kept = Vec::new();
        kept.try_reserve_exact(swaps.len()).map_err(|_| Error::HostAllocation)?;
        kept.extend_from_slice(swaps);
        Ok(kept)
    }
    /// Reserves the kept list, the candidates and the staged directory before any swap is examined.
    fn prepare_swaps(&mut self, swaps: &[OriginalSourceSwap]) -> Result<(Vec<OriginalSourceSwap>, Vec<Candidate>)> {
        let mut kept = Vec::new();
        kept.try_reserve_exact(swaps.len()).map_err(|_| Error::HostAllocation)?;
        let mut candidates: Vec<Candidate> = Vec::new();
        candidates.try_reserve_exact(swaps.len().min(self.exchange_capacity)).map_err(|_| Error::HostAllocation)?;
        if self.overrides.is_empty() {
            self.overrides = vec_filled(N, NONE)?;
        }
        self.staged.try_reserve(candidates.capacity()).map_err(|_| Error::HostAllocation)?;
        self.metadata_bytes()?;
        Ok((kept, candidates))
    }
    fn select_swaps(
        &self,
        cache: &OriginalExpertCache<'_>,
        swaps: &[OriginalSourceSwap],
        kept: &mut Vec<OriginalSourceSwap>,
        candidates: &mut Vec<Candidate>,
    ) -> Result<()> {
        for &s in swaps {
            self.select_swap(cache, s, kept, candidates)?;
        }
        Ok(())
    }
    /// Keeps the swap for the caller and, when its outgoing expert is cached, queues it as a candidate.
    fn select_swap(
        &self,
        cache: &OriginalExpertCache<'_>,
        s: OriginalSourceSwap,
        kept: &mut Vec<OriginalSourceSwap>,
        candidates: &mut Vec<Candidate>,
    ) -> Result<()> {
        let incoming = self.key(s.layer, s.incoming)?;
        let outgoing = self.key(s.layer, s.outgoing)?;
        if !self.has_resident(s.layer, s.incoming) || self.has_resident(s.layer, s.outgoing) {
            kept.push(s);
            return Ok(());
        }
        let q = candidates.len();
        if q >= self.exchange_capacity {
            return Ok(());
        }
        let Some((handle, capacity)) =
            cache.completed_file_source_member(self.context, s.layer, s.outgoing, self.source_digest())?
        else {
            return Ok(());
        };
        let bytes = self.layer_bytes[s.layer];
        self.check_candidate(incoming, outgoing, bytes <= capacity, candidates)?;
        candidates.push((Exchange { incoming, outgoing, q, bytes }, handle, capacity));
        kept.push(s);
        Ok(())
    }
    /// The swap must fit the cached slot and may not overlap an override or another candidate.
    fn check_candidate(&self, incoming: usize, outgoing: usize, fits: bool, candidates: &[Candidate]) -> Result<()> {
        if !fits
            || self.overrides[outgoing] != NONE
            || candidates.iter().any(|(x, _, _)| x.incoming == incoming || x.outgoing == outgoing)
        {
            return Err(Error::InvalidSize);
        }
        Ok(())
    }
    /// Queues every candidate's GPU slot into the exchange arena on `stream` and drains it once.
    fn copy_exchanges(&mut self, candidates: &[Candidate], stream: &mut crate::OriginalGpuStream<'_>) -> Result<()> {
        let arena = self.exchange.as_ref().ok_or(Error::InvalidSize)?;
        let api = self.api.as_ref().ok_or(Error::ContextPoisoned)?;
        let guard = self.context.enter().inspect_err(|_| {
            self.failed = true;
            self.context.poison();
            self.context.retain_driver();
        })?;
        let copies = stream.with_enqueue(|h| {
            for (x, b, capacity) in candidates {
                let b = b.checked_subspan(*capacity, 0, x.bytes)?;
                api.exchange_copy(arena, abi::ArenaSpan { offset: x.q * self.maximum, bytes: x.bytes }, b, h)?;
            }
            Ok(())
        });
        let drain = stream.synchronize();
        let pop = guard.finish();
        let result = combine(combine(copies, drain), pop);
        if result.is_err() {
            self.failed = true;
            self.context.poison();
            self.context.retain_driver();
        }
        result
    }
    /// Actual GPU refill ownership/fill state is validated for every staged member
    /// before RAM reuse, not a caller's "done" bit. Root cache updates only after
    /// the original adaptive completion event; unchanged source offsets then swap.
    pub fn commit_exchanges(&mut self, cache: &OriginalExpertCache<'_>) -> Result<usize> {
        self.live()?;
        cache.validate_file_source_context(self.context)?;
        self.check_staged_filled(cache)?;
        let applied = self.apply_staged()?;
        self.staged.clear();
        let mut c = self.counts.get();
        c.exchanges = c.exchanges.wrapping_add(applied as u64);
        self.counts.set(c);
        Ok(applied)
    }
    fn check_staged_filled(&self, cache: &OriginalExpertCache<'_>) -> Result<()> {
        for x in &self.staged {
            if cache
                .completed_file_source_member(
                    self.context,
                    x.incoming / EXPERTS,
                    x.incoming % EXPERTS,
                    self.source_digest(),
                )?
                .is_none()
            {
                return Err(Error::InvalidSize);
            }
        }
        Ok(())
    }
    /// Swaps the RAM offsets of every staged pair whose override is still current; returns how many applied.
    fn apply_staged(&mut self) -> Result<usize> {
        let mut applied = 0;
        for x in &self.staged {
            let off = self.offsets[x.incoming];
            if self.overrides[x.outgoing] == x.q && off != NONE && self.offsets[x.outgoing] == NONE {
                let from = self.exchange.as_ref().ok_or(Error::InvalidSize)?.part(x.q * self.maximum, x.bytes)?;
                self.arena.as_ref().ok_or(Error::InvalidSize)?.overwrite(off, from)?;
                self.offsets[x.outgoing] = off;
                self.offsets[x.incoming] = NONE;
                applied += 1;
            }
            self.overrides[x.outgoing] = NONE;
        }
        Ok(applied)
    }
}

/// Exact Linux MemAvailable + tightest cgroup-v2 ancestor semantics from
/// expert_source.cpp59/185..280. Snapshot is a guard, never a reservation.
#[cfg(windows)]
pub(super) fn available_memory() -> Result<usize> {
    // No cgroups: the OS-wide available physical memory (free + standby) is the only figure.
    libc::physical_memory()
        .and_then(|(_, available)| usize::try_from(available).ok())
        .filter(|n| *n > 0)
        .ok_or(Error::BudgetExceeded)
}
