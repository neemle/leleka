//! Moved out of the parent module by STRA-338: impl OriginalMmqCopySchedule.

#[allow(unused_imports)]
use super::*;

impl<'ctx> OriginalMmqCopySchedule<'ctx> {
    /// Byte accounting only: the real caller computes retained bank, source
    /// vector and current router-layer capacities before this exclusive loan.
    pub fn retain_host_metadata_charge(&mut self, bytes: usize) -> Result<()> {
        if self.is_failed() {
            return Err(Error::ContextPoisoned);
        }
        if self.metadata_bytes()?.checked_add(bytes).is_none_or(|n| n > 16 << 20) {
            return Err(Error::BudgetExceeded);
        }
        self.host_metadata_outside = bytes;
        Ok(())
    }
    pub fn ring_slots(&self) -> usize {
        self.events.len()
    }
    /// Whether a prompt-chunk expert stream is active.
    pub fn prompt_stream_active(&self) -> bool {
        self.stream.is_some()
    }
    /// prefill.cpp `stream_all` for the rest of this prompt chunk, from `first` (a layer about to run its
    /// MoE) to the last layer: an issuer thread copies every expert the arena cache does not hold, layer by
    /// layer in id order, from the page-locked `bank` into this arena's copy ring, at most `inflight` copies
    /// queued at a time. Only for a registered bank (a pageable one is staged by the ring's `HostStage`).
    /// The caller ends the stream (`end_prompt_stream`) before the row lease or the bank go, on every path.
    pub fn begin_prompt_stream(
        &mut self,
        read: &crate::OriginalDeviceGrRead<'_, '_, 'ctx>,
        bank: &Rc<crate::MappedExpertBank<'ctx>>,
        first: u8,
        bytes_per_second: f64,
    ) -> Result<()> {
        self.begin_stream_inner(read, bank, first, bytes_per_second)
    }
    #[cfg(not(all(
        feature = "cuda-driver",
        any(target_os = "linux", target_os = "windows"),
        target_pointer_width = "64"
    )))]
    pub(super) fn begin_stream_inner(
        &mut self,
        _: &crate::OriginalDeviceGrRead<'_, '_, 'ctx>,
        _: &Rc<crate::MappedExpertBank<'ctx>>,
        _: u8,
        _: f64,
    ) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    #[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
    pub(super) fn begin_stream_inner(
        &mut self,
        read: &crate::OriginalDeviceGrRead<'_, '_, 'ctx>,
        bank: &Rc<crate::MappedExpertBank<'ctx>>,
        first: u8,
        bytes_per_second: f64,
    ) -> Result<()> {
        use crate::ffi::original_stager::Api as StagerApi;
        self.stream_admit(read, bank, first)?;
        let lease = read.lease();
        let ring = lease.copy_ring_slots()?;
        let mut targets = Vec::new();
        targets.try_reserve_exact(ring).map_err(|_| Error::HostAllocation)?;
        for index in 0..ring {
            targets.push(lease.copy_ring_span(index)?);
        }
        let entries = Self::stream_entries(lease, bank, first, &targets)?;
        let api = StagerApi::load()?;
        let events = self.stream_make_events(&api, ring)?;
        let _ = bytes_per_second;
        self.stream_launch(api, bank, (first, ring), (entries, targets), events)
    }
    /// End the chunk's expert stream: stop and join the issuer, drain the copy and compute streams, release the
    /// raw events. Idempotent; a failure poisons the schedule.
    pub fn end_prompt_stream(&mut self) -> Result<()> {
        let Some(mut stream) = self.stream.take() else { return Ok(()) };
        let stopped = stream.stop();
        let copy = self.copy.as_ref().map_or(Ok(()), OriginalGpuStream::synchronize);
        let compute = self.compute.as_ref().map_or(Ok(()), OriginalGpuStream::synchronize);
        let stream_ms = self.stream_started.take().map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3);
        // drains are context-wide again (the copy stream is idle or the schedule is failed)
        crate::compute_drain::set_background(0);
        let flushed = self.context.flush_deferred_frees();
        let compute = combine(compute, flushed);
        if copy.is_ok() && compute.is_ok() {
            stream.report(stream_ms);
        }
        drop(stream);
        let drained = combine(copy, compute);
        let mut result = combine(stopped, drained);
        let events = std::mem::take(&mut self.stream_events);
        if result.is_ok() {
            result = self.destroy_stream_events(&events);
        } else {
            self.failed = true;
            std::mem::forget(events);
        }
        self.stream_bank.take();
        result
    }
    #[cfg(not(all(
        feature = "cuda-driver",
        any(target_os = "linux", target_os = "windows"),
        target_pointer_width = "64"
    )))]
    pub(super) fn destroy_stream_events(&self, _: &[usize]) -> Result<()> {
        Ok(())
    }
    #[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
    pub(super) fn destroy_stream_events(&self, events: &[usize]) -> Result<()> {
        let api = crate::ffi::original_stager::Api::load()?;
        let guard = self.context.enter()?;
        let mut result = Ok(());
        for e in events {
            result = combine(result, api.event_destroy(*e));
        }
        combine(result, guard.finish())
    }
    /// Bounded Rust metadata includes conservative actual private event/API/Rc
    /// storage. CUDA's opaque residency remains actual physical room, not zero.
    pub fn metadata_bytes(&self) -> Result<usize> {
        self.events
            .capacity()
            .checked_mul(std::mem::size_of::<Events<'_>>() + 1024)
            .and_then(|n| n.checked_add(std::mem::size_of::<Self>() + 1024))
            .ok_or(Error::BudgetExceeded)
    }
    pub fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(c, self.context) {
            return Err(Error::ContextMismatch);
        }
        if self.failed || self.closed || c.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        self.copy.as_ref().ok_or(Error::ContextPoisoned)?.validate_context(c)?;
        self.compute.as_ref().ok_or(Error::ContextPoisoned)?.validate_context(c)
    }
    pub fn is_failed(&self) -> bool {
        self.failed || self.closed || self.context.is_poisoned()
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    pub(super) fn close_inner(&mut self) -> Result<()> {
        if self.closed {
            return Ok(());
        }
        let ended = self.end_prompt_stream();
        self.closed = true;
        let copy = self.copy.as_ref().map_or(Ok(()), OriginalGpuStream::synchronize);
        let compute = self.compute.as_ref().map_or(Ok(()), OriginalGpuStream::synchronize);
        let result = combine(ended, combine(copy, compute));
        let result = self.close_host(result);
        let result = self.close_events(result);
        let result = self.close_streams(result);
        if result.is_err() {
            self.failed = true;
            if let Some(api) = self.api.take() {
                std::mem::forget(api);
            }
        }
        result
    }

    /// Closes the host stage when everything before it succeeded; otherwise a DMA may still read it, so it leaks.
    fn close_host(&mut self, mut result: Result<()>) -> Result<()> {
        if let Some(mut host) = self.host.take() {
            if result.is_ok() {
                result = combine(result, host.close());
            } else {
                // a DMA may still read a buffer: keep the allocation and the helpers' state
                std::mem::forget(host);
            }
        }
        result
    }

    fn close_events(&mut self, mut result: Result<()>) -> Result<()> {
        for event in self.host_events.drain(..) {
            result = combine(result, event.close());
        }
        for events in &mut self.events {
            if let Some(e) = events.copied.take() {
                result = combine(result, e.close());
            }
            if let Some(e) = events.used.take() {
                result = combine(result, e.close());
            }
        }
        result
    }

    fn close_streams(&mut self, mut result: Result<()>) -> Result<()> {
        if let Some(s) = self.copy.take() {
            result = combine(result, s.close());
        }
        if let Some(s) = self.compute.take() {
            result = combine(result, s.close());
        }
        if let Some((_, status)) = self.status_pool.take() {
            result = combine(result, status.release());
        }
        result
    }
}

#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
impl<'ctx> OriginalMmqCopySchedule<'ctx> {
    fn stream_admit(
        &self,
        read: &crate::OriginalDeviceGrRead<'_, '_, 'ctx>,
        bank: &Rc<crate::MappedExpertBank<'ctx>>,
        first: u8,
    ) -> Result<()> {
        self.validate_context(self.context)?;
        if self.stream.is_some()
            || bank.pageable()
            || !bank.cache_context_matches(self.context)
            || first >= 48
            || !read.context_matches(self.context)
        {
            return Err(Error::InvalidProjectionShape);
        }
        Ok(())
    }

    /// One stream entry per expert of layers `first..48` that the arena cache does not already hold.
    fn stream_entries(
        lease: &crate::OriginalPromptRows<'_, '_, 'ctx>,
        bank: &Rc<crate::MappedExpertBank<'ctx>>,
        first: u8,
        targets: &[(ffi::BufferHandle, usize)],
    ) -> Result<Vec<StreamEntry>> {
        let aligned_copy = crate::mapped_expert_bank::aligned_copy_enabled();
        let mut entries = Vec::new();
        entries.try_reserve_exact((48 - usize::from(first)) * 512).map_err(|_| Error::HostAllocation)?;
        for layer in first..48 {
            for expert in 0..512u32 {
                if lease.cache_expert_span(usize::from(layer), expert as usize)?.is_some() {
                    continue;
                }
                entries.push(Self::stream_entry(bank, (layer, expert), aligned_copy, targets)?);
            }
        }
        Ok(entries)
    }

    /// The entry of one expert: its page-aligned supersets side by side at page offsets when they fit the slot
    /// (claude/ledger), else the exact pieces back to back.
    fn stream_entry(
        bank: &Rc<crate::MappedExpertBank<'ctx>>,
        (layer, expert): (u8, u32),
        aligned_copy: bool,
        targets: &[(ffi::BufferHandle, usize)],
    ) -> Result<StreamEntry> {
        let exact = bank.expert_pieces(layer, expert)?;
        let slot_bytes = targets.iter().map(|t| t.1).min().unwrap_or(0);
        let mut entry = None;
        if aligned_copy {
            entry = Self::aligned_entry(bank, (layer, expert), exact, slot_bytes)?;
        }
        match entry {
            Some(e) => Ok(e),
            None => Self::exact_entry((layer, expert), exact, slot_bytes),
        }
    }

    /// The expert's page-aligned supersets side by side, or none when they do not fit the slot.
    fn aligned_entry(
        bank: &Rc<crate::MappedExpertBank<'ctx>>,
        (layer, expert): (u8, u32),
        exact: [(usize, usize); 3],
        slot_bytes: usize,
    ) -> Result<Option<StreamEntry>> {
        let sup = bank.expert_pieces_aligned(layer, expert)?;
        let mut dest = [0usize; 3];
        let mut at = [0usize; 3];
        let mut off = 0usize;
        for i in 0..3 {
            dest[i] = off;
            at[i] = off + sup[i].2;
            off += sup[i].1.div_ceil(4096) * 4096;
        }
        if off <= slot_bytes {
            return Ok(Some(StreamEntry {
                layer,
                expert,
                pieces: [(sup[0].0, sup[0].1), (sup[1].0, sup[1].1), (sup[2].0, sup[2].1)],
                exact,
                dest,
                at,
            }));
        }
        Ok(None)
    }

    /// The expert's exact pieces back to back.
    fn exact_entry((layer, expert): (u8, u32), exact: [(usize, usize); 3], slot_bytes: usize) -> Result<StreamEntry> {
        let bytes: usize = exact.iter().map(|p| p.1).sum();
        if bytes > slot_bytes {
            return Err(Error::InvalidSize);
        }
        let dest = [0, exact[0].1, exact[0].1 + exact[1].1];
        Ok(StreamEntry { layer, expert, pieces: exact, exact, dest, at: dest })
    }

    /// Starts the issuer thread on the copy stream; on failure destroys the events.
    fn stream_launch(
        &mut self,
        api: crate::ffi::original_stager::Api,
        bank: &Rc<crate::MappedExpertBank<'ctx>>,
        (first, ring): (u8, usize),
        (entries, targets): (Vec<StreamEntry>, Vec<(ffi::BufferHandle, usize)>),
        events: Vec<usize>,
    ) -> Result<()> {
        use crate::ffi::original_stager::Api as StagerApi;
        let (copied, used, starts) = Self::split_events(&events, ring);
        let copy = self.copy.as_mut().ok_or(Error::ContextPoisoned)?.with_enqueue(Ok)?;
        // the copies must follow everything the compute path queued so far on its own streams
        self.context.synchronize()?;
        let context_token = StagerApi::context_token(self.context.handle.ok_or(Error::ContextPoisoned)?);
        let topup = Self::prefill_topup();
        match ChunkStream::start(api, copy, first, entries, targets, copied, used, starts, topup, context_token) {
            Ok(stream) => {
                self.adopt_stream(stream, bank, events, copy);
                Ok(())
            }
            Err(primary) => {
                self.destroy_failed_start_events(&events)?;
                Err(primary)
            }
        }
    }

    fn adopt_stream(
        &mut self,
        stream: ChunkStream,
        bank: &Rc<crate::MappedExpertBank<'ctx>>,
        events: Vec<usize>,
        copy: usize,
    ) {
        // from here the compute path's drains stop waiting for the copy stream (end_prompt_stream restores them)
        crate::compute_drain::set_background(copy);
        self.stream_started = Some(std::time::Instant::now());
        self.stream = Some(stream);
        self.stream_bank = Some(Rc::clone(bank));
        self.stream_events = events;
    }

    /// The `copied`, `used` and `start` blocks of the event list.
    fn split_events(events: &[usize], ring: usize) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
        (events[..ring].to_vec(), events[ring..2 * ring].to_vec(), events[2 * ring..].to_vec())
    }

    fn prefill_topup() -> usize {
        std::env::var("LELEKA_PREFILL_TOPUP").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(48)
    }

    /// Destroys the raw events of a stream that failed to start (best effort).
    fn destroy_failed_start_events(&self, events: &[usize]) -> Result<()> {
        use crate::ffi::original_stager::Api as StagerApi;
        let guard = self.context.enter()?;
        let loaded = StagerApi::load();
        if let Ok(api) = loaded {
            for e in events {
                let _ = api.event_destroy(*e);
            }
        }
        let _ = guard.finish();
        Ok(())
    }

    /// Creates the `copied`, `used` and `start` event blocks (`ring` events each; timing events when the
    /// statistics are on); on failure destroys the events already created.
    /// Pushes `count` events; with the statistics on, `copied` (first block) and `start` (third block) carry
    /// timestamps.
    fn create_events(
        api: &crate::ffi::original_stager::Api,
        events: &mut Vec<usize>,
        (count, ring, stats): (usize, usize, bool),
    ) -> Result<()> {
        events.try_reserve_exact(count).map_err(|_| Error::HostAllocation)?;
        for i in 0..count {
            events.push(if stats && (i < ring || i >= 2 * ring) {
                api.event_create_timing()?
            } else {
                api.event_create()?
            });
        }
        Ok(())
    }

    fn stream_make_events(&self, api: &crate::ffi::original_stager::Api, ring: usize) -> Result<Vec<usize>> {
        let guard = self.context.enter()?;
        let mut events = Vec::new();
        let stats = std::env::var_os("LELEKA_PREFILL_COPY_STATS").is_some_and(|v| v == "1");
        let per_slot = if stats { 3 } else { 2 };
        let created = Self::create_events(api, &mut events, (per_slot * ring, ring, stats));
        let pop = guard.finish();
        if let Err(primary) = combine(created, pop) {
            let guard = self.context.enter()?;
            for e in &events {
                let _ = api.event_destroy(*e);
            }
            let _ = guard.finish();
            return Err(primary);
        }
        Ok(events)
    }
}
