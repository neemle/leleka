//! Prompt-stream start of `OriginalMmqCopySchedule` (STRA-338 size split of `original_mmq_copy_schedule.rs`).

use super::{ChunkStream, Error, OriginalMmqCopySchedule, Rc, Result, StreamEntry, chunk_stream, combine, ffi};

/// What the prompt stream copies: the first layer, the ring size, the entries in stream order and the ring slots.
pub(super) struct StreamPlan {
    pub(super) first: u8,
    pub(super) ring: usize,
    pub(super) entries: Vec<StreamEntry>,
    pub(super) targets: Vec<(ffi::BufferHandle, usize)>,
}

impl<'ctx> OriginalMmqCopySchedule<'ctx> {
    pub(super) fn stream_admit(
        &self,
        read: &crate::OriginalDeviceGrRead<'_, '_, 'ctx>,
        bank: &Rc<crate::MappedExpertBank<'ctx>>,
        first: u8,
    ) -> Result<()> {
        self.validate_context(self.context)?;
        if self.stream.is_some()
            || bank.pageable()
            || !bank.cache_context_matches(self.context)
            || usize::from(first) >= bank.layers()
            || !read.context_matches(self.context)
        {
            return Err(Error::InvalidProjectionShape);
        }
        Ok(())
    }

    /// One stream entry per expert of the layers from `first` on that the arena cache does not already hold.
    pub(super) fn stream_entries(
        lease: &crate::OriginalPromptRows<'_, '_, 'ctx>,
        bank: &Rc<crate::MappedExpertBank<'ctx>>,
        first: u8,
        targets: &[(ffi::BufferHandle, usize)],
    ) -> Result<Vec<StreamEntry>> {
        let aligned_copy = crate::mapped_expert_bank::aligned_copy_enabled();
        let mut entries = Vec::new();
        let (layers, experts) = (bank.layers(), bank.experts() as u32);
        let count = layers.saturating_sub(usize::from(first)) * experts as usize;
        entries.try_reserve_exact(count).map_err(|_| Error::HostAllocation)?;
        for layer in first..layers as u8 {
            for expert in 0..experts {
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
    pub(super) fn stream_entry(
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
    pub(super) fn aligned_entry(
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
    pub(super) fn exact_entry(
        (layer, expert): (u8, u32),
        exact: [(usize, usize); 3],
        slot_bytes: usize,
    ) -> Result<StreamEntry> {
        let bytes: usize = exact.iter().map(|p| p.1).sum();
        if bytes > slot_bytes {
            return Err(Error::InvalidSize);
        }
        let dest = [0, exact[0].1, exact[0].1 + exact[1].1];
        Ok(StreamEntry { layer, expert, pieces: exact, exact, dest, at: dest })
    }

    /// Starts the issuer thread on the copy stream; on failure destroys the events.
    pub(super) fn stream_launch(
        &mut self,
        api: crate::ffi::original_stager::Api,
        bank: &Rc<crate::MappedExpertBank<'ctx>>,
        plan: StreamPlan,
        events: Vec<usize>,
    ) -> Result<()> {
        use crate::ffi::original_stager::Api as StagerApi;
        let StreamPlan { first, ring, entries, targets } = plan;
        let (copied, used, starts) = Self::split_events(&events, ring);
        let copy = self.copy.as_mut().ok_or(Error::ContextPoisoned)?.with_enqueue(Ok)?;
        // the copies must follow everything the compute path queued so far on its own streams
        self.context.synchronize()?;
        let context_token = StagerApi::context_token(self.context.handle.ok_or(Error::ContextPoisoned)?);
        let topup = Self::prefill_topup();
        let context = context_token;
        let parts = chunk_stream::CoreParts { api, entries, targets, copied, used, starts, copy, topup, context };
        self.start_stream(first, parts, (bank, events))
    }

    /// Starts the issuer thread over `parts`; on failure destroys the events.
    fn start_stream(
        &mut self,
        first: u8,
        parts: chunk_stream::CoreParts,
        (bank, events): (&Rc<crate::MappedExpertBank<'ctx>>, Vec<usize>),
    ) -> Result<()> {
        let copy = parts.copy;
        match ChunkStream::start(first, parts) {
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

    pub(super) fn adopt_stream(
        &mut self,
        stream: ChunkStream,
        bank: &Rc<crate::MappedExpertBank<'ctx>>,
        events: Vec<usize>,
        copy: usize,
    ) {
        // from here the compute path's drains stop waiting for the copy stream (end_prompt_stream restores them)
        crate::compute_drain::set_background(copy);
        // Measurement timer, not decision logic (instant-now exception in architecture.json).
        self.stream_started = Some(std::time::Instant::now());
        self.stream = Some(stream);
        self.stream_bank = Some(Rc::clone(bank));
        self.stream_events = events;
    }

    /// The `copied`, `used` and `start` blocks of the event list.
    pub(super) fn split_events(events: &[usize], ring: usize) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
        (events[..ring].to_vec(), events[ring..2 * ring].to_vec(), events[2 * ring..].to_vec())
    }

    pub(super) fn prefill_topup() -> usize {
        crate::settings::var("LELEKA_PREFILL_TOPUP").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(48)
    }

    /// Destroys the raw events of a stream that failed to start (best effort).
    pub(super) fn destroy_failed_start_events(&self, events: &[usize]) -> Result<()> {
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
    pub(super) fn create_events(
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

    pub(super) fn stream_make_events(&self, api: &crate::ffi::original_stager::Api, ring: usize) -> Result<Vec<usize>> {
        let guard = self.context.enter()?;
        let mut events = Vec::new();
        let stats = crate::settings::var_os("LELEKA_PREFILL_COPY_STATS").is_some_and(|v| v == "1");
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
