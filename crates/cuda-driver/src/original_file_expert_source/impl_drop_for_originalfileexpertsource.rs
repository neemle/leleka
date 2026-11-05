//! Moved out of the parent module by STRA-338: impl Drop_for_OriginalFileExpertSource, impl OriginalFileExpertSource, fn available_memory.

#[allow(unused_imports)]
use super::*;

impl Drop for OriginalFileExpertSource<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
impl OriginalFileExpertSource<'_> {
    pub fn reserve_exchanges(&mut self, n: usize) -> Result<()> {
        self.live()?;
        if n <= self.exchange_capacity {
            return Ok(());
        }
        if !self.staged.is_empty() || n == 0 {
            return Err(Error::InvalidSize);
        }
        let bytes = n.checked_mul(self.maximum).ok_or(Error::InvalidSize)?;
        self.admit_extra(bytes)?;
        self.staged
            .try_reserve_exact(n.saturating_sub(self.staged.len()))
            .map_err(|_| Error::HostAllocation)?;
        self.metadata_bytes()?;
        let guard = self.context.enter().inspect_err(|_| {
            self.failed = true;
            self.context.poison();
            self.context.retain_driver();
        })?;
        let operation = (|| {
            let api = self.api.as_ref().ok_or(Error::ContextPoisoned)?;
            if let Some(old) = self.exchange.as_mut() {
                api.close(old)?;
            }
            self.exchange = None;
            self.exchange_capacity = 0;
            self.exchange = Some(api.exchange_allocate(bytes)?);
            self.exchange_capacity = n;
            Ok(())
        })();
        let pop = guard.finish();
        let r = combine(operation, pop);
        if r.is_err() {
            self.failed = true;
            self.context.poison();
            self.context.retain_driver();
        }
        r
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
        self.live()?;
        cache.validate_file_source_context(self.context)?;
        stream.validate_context(self.context)?;
        if !self.ready || swaps.is_empty() {
            let mut kept = Vec::new();
            kept.try_reserve_exact(swaps.len())
                .map_err(|_| Error::HostAllocation)?;
            kept.extend_from_slice(swaps);
            return Ok(kept);
        }
        if !self.staged.is_empty() {
            return Err(Error::InvalidSize);
        }
        let mut kept = Vec::new();
        kept.try_reserve_exact(swaps.len())
            .map_err(|_| Error::HostAllocation)?;
        let mut candidates: Vec<(Exchange, crate::ffi::BufferHandle, usize)> = Vec::new();
        candidates
            .try_reserve_exact(swaps.len().min(self.exchange_capacity))
            .map_err(|_| Error::HostAllocation)?;
        if self.overrides.is_empty() {
            self.overrides = vec_filled(N, NONE)?;
        }
        self.staged
            .try_reserve(candidates.capacity())
            .map_err(|_| Error::HostAllocation)?;
        self.metadata_bytes()?;
        for &s in swaps {
            let incoming = key(s.layer, s.incoming)?;
            let outgoing = key(s.layer, s.outgoing)?;
            if !self.has_resident(s.layer, s.incoming) || self.has_resident(s.layer, s.outgoing) {
                kept.push(s);
                continue;
            }
            let q = candidates.len();
            if q >= self.exchange_capacity {
                continue;
            }
            let Some((handle, capacity)) = cache.completed_file_source_member(
                self.context,
                s.layer,
                s.outgoing,
                self.source_digest(),
            )?
            else {
                continue;
            };
            let bytes = self.layer_bytes[s.layer];
            if bytes > capacity
                || self.overrides[outgoing] != NONE
                || candidates
                    .iter()
                    .any(|(x, _, _)| x.incoming == incoming || x.outgoing == outgoing)
            {
                return Err(Error::InvalidSize);
            }
            candidates.push((
                Exchange {
                    incoming,
                    outgoing,
                    q,
                    bytes,
                },
                handle,
                capacity,
            ));
            kept.push(s);
        }
        if candidates.is_empty() {
            return Ok(kept);
        }
        let arena = self.exchange.as_ref().ok_or(Error::InvalidSize)?;
        let api = self.api.as_ref().ok_or(Error::ContextPoisoned)?;
        let guard = self.context.enter().inspect_err(|_| {
            self.failed = true;
            self.context.poison();
            self.context.retain_driver();
        })?;
        let copies = stream.with_enqueue(|h| {
            for (x, b, capacity) in &candidates {
                let b = b.checked_subspan(*capacity, 0, x.bytes)?;
                api.exchange_copy(arena, x.q * self.maximum, b, x.bytes, h)?;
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
            return result.map(|_| kept);
        }
        self.live()?;
        for (x, _, _) in candidates {
            self.overrides[x.outgoing] = x.q;
            self.staged.push(x);
        }
        Ok(kept)
    }
    /// Actual GPU refill ownership/fill state is validated for every staged member
    /// before RAM reuse, not a caller's "done" bit. Root cache updates only after
    /// the original adaptive completion event; unchanged source offsets then swap.
    pub fn commit_exchanges(&mut self, cache: &OriginalExpertCache<'_>) -> Result<usize> {
        self.live()?;
        cache.validate_file_source_context(self.context)?;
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
        let mut applied = 0;
        for x in &self.staged {
            let off = self.offsets[x.incoming];
            if self.overrides[x.outgoing] == x.q && off != NONE && self.offsets[x.outgoing] == NONE
            {
                let from = self
                    .exchange
                    .as_ref()
                    .ok_or(Error::InvalidSize)?
                    .part(x.q * self.maximum, x.bytes)?;
                self.arena
                    .as_ref()
                    .ok_or(Error::InvalidSize)?
                    .overwrite(off, from)?;
                self.offsets[x.outgoing] = off;
                self.offsets[x.incoming] = NONE;
                applied += 1;
            }
            self.overrides[x.outgoing] = NONE;
        }
        self.staged.clear();
        let mut c = self.counts.get();
        c.exchanges = c.exchanges.wrapping_add(applied as u64);
        self.counts.set(c);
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
