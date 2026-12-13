//! Construction phases of `Ring::new`, split out by STRA-338 (size). Every phase keeps the original statement
//! order and error handling; `Ring::init` runs them in the order the former closure ran them.

use super::{
    COMMAND_CAP, Context, DeviceBuffer, Error, FORMATS, GroupArena, HostStage, Job, MmqFormat, OriginalEventKind,
    OriginalMmqCopySchedule, Rc, ResidentExpertBankSpan, Result, Ring, Slot, Source, TMP, TensorRole, ffi, host_stage,
    kind,
};

/// Layer-wide numbers every construction phase needs.
pub(in super::super) struct RingPlan {
    pub(in super::super) layer: usize,
    pub(in super::super) groups: usize,
    pub(in super::super) formats: [MmqFormat; 3],
    /// raw bytes of one gate or up matrix
    pub(in super::super) gu: usize,
    /// raw bytes of one down matrix
    pub(in super::super) down: usize,
    /// bytes of one expert blob (gate + up + down)
    pub(in super::super) blob: usize,
    /// number of stage slots of the arena
    pub(in super::super) count: usize,
}

impl<'read, 'ctx> Ring<'read, 'ctx> {
    /// Rejects a read, bank, layer, span list or format set the literal ring cannot serve.
    pub(super) fn validate_new(
        context: &'ctx Context<'ctx>,
        read: &crate::OriginalDeviceGrRead<'_, '_, 'ctx>,
        bank: &crate::MappedExpertBank<'ctx>,
        (layer, groups, nspans): (usize, usize, usize),
        formats: &[MmqFormat; 3],
    ) -> Result<()> {
        if !read.context_matches(context)
            || !bank.cache_context_matches(context)
            || layer >= bank.layers()
            || nspans == 0
            || nspans > bank.experts()
            || groups != nspans.div_ceil(16)
            || formats[0] != formats[1]
            || formats[0].is_down()
            || !formats[2].is_down()
        {
            return Err(Error::InvalidProjectionShape);
        }
        Ok(())
    }

    /// `(gate/up bytes, down bytes, blob bytes)` of one expert.
    pub(in super::super) fn blob_geometry(formats: &[MmqFormat; 3]) -> Result<(usize, usize, usize)> {
        let gu = formats[0].layout(1)?.raw_weight;
        let down = formats[2].layout(1)?.raw_weight;
        let blob = gu.checked_mul(2).and_then(|n| n.checked_add(down)).ok_or(Error::InvalidSize)?;
        Ok((gu, down, blob))
    }

    /// An owner with no slots, sources or commands yet.
    pub(super) fn empty(
        context: &'ctx Context<'ctx>,
        read: &'read crate::OriginalDeviceGrRead<'_, '_, 'ctx>,
        bank: Rc<crate::MappedExpertBank<'ctx>>,
        schedule: &'read mut OriginalMmqCopySchedule<'ctx>,
        layer: usize,
    ) -> Self {
        Self {
            context,
            read,
            bank: Some(bank),
            schedule,
            slots: Vec::new(),
            sources: Vec::new(),
            commands: Vec::new(),
            status: None,
            flags: Vec::new(),
            stage_next: 0,
            staging: false,
            streamed: false,
            layer: layer as u8,
            stage_done: 0,
            reserved: 0,
            submitted: false,
            drained: false,
            closed: false,
        }
    }

    /// Everything the former construction closure did after the owner existed; on error the caller closes the owner.
    pub(super) fn init(&mut self, spans: &'read [[ResidentExpertBankSpan; 3]], plan: &RingPlan) -> Result<()> {
        self.reserve_buffers(spans.len(), plan)?;
        self.check_metadata_budget()?;
        self.admit_slots(plan)?;
        self.admit_sources(spans, plan)?;
        self.record_ring_misses(plan);
        self.adopt_prefetch(plan)?;
        self.attach_stream(plan)?;
        let jobs = self.plan_host_jobs(plan)?;
        self.admit_status(plan)?;
        self.start_jobs(jobs, plan)
    }

    fn start_jobs(&mut self, jobs: Vec<Job>, plan: &RingPlan) -> Result<()> {
        // The old input quantization/metadata upload used default stream.
        // Admit that dependency once before starting nonblocking producers.
        let sync_span = crate::host_profile::span("ring.init_sync");
        self.context.synchronize()?;
        drop(sync_span);
        if !jobs.is_empty() {
            self.start_host_stage(jobs, plan)?;
        }
        Ok(())
    }

    fn reserve_buffers(&mut self, nspans: usize, plan: &RingPlan) -> Result<()> {
        self.slots.try_reserve_exact(plan.count).map_err(|_| Error::HostAllocation)?;
        self.sources.try_reserve_exact(nspans).map_err(|_| Error::HostAllocation)?;
        self.commands.try_reserve_exact(COMMAND_CAP).map_err(|_| Error::HostAllocation)?;
        self.flags.try_reserve_exact(plan.groups * 16).map_err(|_| Error::HostAllocation)?;
        self.flags.resize(plan.groups * 16, 0);
        Ok(())
    }

    fn check_metadata_budget(&self) -> Result<()> {
        // Includes actual fixed ABI storage conservatively (<=512B each),
        // plus actual vector capacities; no second unbounded launch list.
        if self
            .metadata_bytes()?
            .checked_add(self.schedule.metadata_bytes()?)
            .and_then(|n| n.checked_add(self.schedule.host_metadata_outside))
            .is_none_or(|n| n > 16 * 1024 * 1024)
        {
            return Err(Error::BudgetExceeded);
        }
        Ok(())
    }

    /// Every stage slot must hold a blob, be GPU-addressable, and overlap neither another slot nor a temporary role.
    fn admit_slots(&mut self, plan: &RingPlan) -> Result<()> {
        let read = self.read;
        for index in 0..plan.count {
            let (h, n) = read.stage_span(index)?;
            if n < plan.blob {
                return Err(Error::InvalidSize);
            }
            h.validate_projection_extent(n, 256)?;
            for slot in &self.slots {
                if h.overlaps(n, slot.span, slot.bytes) {
                    return Err(Error::OutputAliasesInput);
                }
            }
            for role in 0..TMP {
                let (a, n) = GroupArena::span(read, role)?;
                if h.overlaps(plan.blob, a, n) {
                    return Err(Error::OutputAliasesInput);
                }
            }
            self.slots.push(Slot { span: h, bytes: n, state: Default::default() });
        }
        Ok(())
    }

    fn admit_sources(&mut self, spans: &'read [[ResidentExpertBankSpan; 3]], plan: &RingPlan) -> Result<()> {
        let bank = self.bank.as_ref().ok_or(Error::ContextPoisoned)?;
        for (i, spans) in spans.iter().enumerate() {
            let ordered = i == 0 || spans[0].expert() > self.sources[i - 1].spans[0].expert();
            Self::check_source_spans(bank, spans, ordered, plan).map_err(|e| self.traced("sources.spans", i, e))?;
            let resident = self.resident_blob(spans[0].expert() as usize, plan)?;
            let source = Source { spans, resident, slot: None, job: None, entry: None, dest: None, prefetched: false };
            self.sources.push(source);
        }
        Ok(())
    }

    pub(super) fn check_source_spans(
        bank: &crate::MappedExpertBank<'ctx>,
        spans: &[ResidentExpertBankSpan; 3],
        ordered: bool,
        plan: &RingPlan,
    ) -> Result<()> {
        if !bank.eligible(spans)
            || !matches!(spans[0].role(),TensorRole::Layer{layer:l,..} if usize::from(l)==plan.layer)
            || !ordered
        {
            return Err(Error::InvalidProjectionShape);
        }
        for (role, span) in spans.iter().enumerate() {
            let actual = bank.cache_source(span)?;
            if span.raw_kind() != kind(plan.formats[role]) || actual.len() != if role < 2 { plan.gu } else { plan.down }
            {
                return Err(Error::InvalidProjectionShape);
            }
        }
        Ok(())
    }

    /// The gate, up and down spans of an expert that already sits in the arena cache.
    fn resident_blob(&self, expert: usize, plan: &RingPlan) -> Result<Option<[ffi::BufferHandle; 3]>> {
        self.read
            .cache_span(plan.layer, expert)?
            .map(|(h, n)| {
                if n < plan.blob {
                    return Err(Error::InvalidSize);
                }
                Ok([
                    h.checked_subspan(n, 0, plan.gu)?,
                    h.checked_subspan(n, plan.gu, plan.gu)?,
                    h.checked_subspan(n, plan.gu * 2, plan.down)?,
                ])
            })
            .transpose()
    }

    /// With an active chunk stream for this layer, every non-resident expert is the stream's entry.
    fn attach_stream(&mut self, plan: &RingPlan) -> Result<()> {
        let Some(stream) = self.schedule.stream.as_ref() else { return Ok(()) };
        if !stream.next_layer_is(plan.layer as u8) {
            return Err(self.traced("stream.layer", 0, Error::InvalidProjectionShape));
        }
        for index in 0..self.sources.len() {
            let entry = self.stream_entry(index, plan).map_err(|(check, e)| self.traced(check, index, e))?;
            self.sources[index].entry = entry;
        }
        self.streamed = true;
        Ok(())
    }

    /// The chunk stream's entry of a non-resident source (`None` for a resident one), or the refused check.
    fn stream_entry(&self, index: usize, plan: &RingPlan) -> std::result::Result<Option<usize>, (&'static str, Error)> {
        let source = &self.sources[index];
        if source.resident.is_some() {
            return Ok(None);
        }
        let poisoned = || ("stream.bank", Error::ContextPoisoned);
        let bank = self.bank.as_ref().ok_or_else(poisoned)?;
        let stream = self.schedule.stream.as_ref().ok_or_else(poisoned)?;
        let refused = |check| (check, Error::InvalidProjectionShape);
        let entry = stream.entry(plan.layer as u8, source.spans[0].expert()).ok_or(refused("stream.no_entry"))?;
        // the stream copies exactly the bytes this span names
        let pieces = Self::source_pieces(bank, source.spans).map_err(|e| ("stream.pieces", e))?;
        if !stream.entry_matches(entry, pieces) {
            return Err(refused("stream.entry_bytes"));
        }
        Ok(Some(entry))
    }

    /// The gate, up and down host ranges of one expert.
    pub(super) fn source_pieces<'b>(
        bank: &'b crate::MappedExpertBank<'ctx>,
        spans: &[ResidentExpertBankSpan; 3],
    ) -> Result<[&'b [u8]; 3]> {
        Ok([bank.cache_source(&spans[0])?, bank.cache_source(&spans[1])?, bank.cache_source(&spans[2])?])
    }

    /// One expert's ranges as the host stager takes them: address, length and the finite check of their kind.
    fn staged_pieces(
        bank: &crate::MappedExpertBank<'ctx>,
        plan: &RingPlan,
        spans: &[ResidentExpertBankSpan; 3],
    ) -> Result<[(usize, usize, u32); 3]> {
        let ranges = Self::source_pieces(bank, spans)?;
        let mut pieces = [(0usize, 0usize, 0u32); 3];
        for (role, (bytes, span)) in ranges.iter().zip(spans).enumerate() {
            let layout = plan.formats[role].layout(1)?;
            let kind = host_stage::staged_check_kind(span.raw_kind(), layout.columns / layout.qk);
            pieces[role] = (bytes.as_ptr() as usize, bytes.len(), kind);
        }
        Ok(pieces)
    }

    /// Experts not page-locked (a pageable bank) are copied by the host stager's helpers into page-locked
    /// buffers, in launch order, ahead of their DMAs.
    fn plan_host_jobs(&mut self, plan: &RingPlan) -> Result<Vec<Job>> {
        let bank = self.bank.as_ref().ok_or(Error::ContextPoisoned)?;
        let mut jobs = Vec::new();
        for source in &mut self.sources {
            if source.resident.is_none() && source.entry.is_none() && bank.host_staged(source.spans) {
                let pieces = Self::staged_pieces(bank, plan, source.spans)?;
                source.job = Some(jobs.len());
                jobs.push(Job { pieces, priority: 0 });
            }
        }
        if !jobs.is_empty() {
            let bytes = jobs.len().saturating_mul(plan.blob);
            let priority = host_stage::layer_priority((plan.layer, bank.layers()), bytes);
            for job in &mut jobs {
                job.priority = priority;
            }
        }
        Ok(jobs)
    }

    /// Checks the device budget for the status words and takes (or allocates) their buffer.
    fn admit_status(&mut self, plan: &RingPlan) -> Result<()> {
        let context = self.context;
        let charge = plan.groups * 16;
        let required = charge.checked_add(128 * 1024 * 1024).ok_or(Error::BudgetExceeded)?;
        if context.allocated_bytes().checked_add(required).is_none_or(|n| n > context.budget)
            || context.memory_info()?.0 < required
        {
            return Err(Error::BudgetExceeded);
        }
        self.status = Some(self.status_buffer(charge)?);
        Ok(())
    }

    /// The pooled status buffer when it is large enough, else a fresh one (the pooled one is released).
    fn status_buffer(&mut self, charge: usize) -> Result<DeviceBuffer<'ctx>> {
        match self.schedule.status_pool.take() {
            Some((bytes, buffer)) if bytes >= charge => Ok(buffer),
            Some((_, other)) => {
                other.release()?;
                self.context.allocate(charge.max(512))
            }
            None => self.context.allocate(charge.max(512)),
        }
    }

    fn start_host_stage(&mut self, jobs: Vec<Job>, plan: &RingPlan) -> Result<()> {
        let pageable = self.bank.as_ref().ok_or(Error::ContextPoisoned)?.pageable();
        Self::ensure_host_stage(self.context, &mut *self.schedule, plan.blob, pageable)?;
        self.schedule.host.as_mut().ok_or(Error::ContextPoisoned)?.start(jobs)?;
        self.staging = true;
        Ok(())
    }

    /// Replaces a host stage whose buffers are smaller than `blob` and creates one when none exists.
    fn ensure_host_stage(
        context: &'ctx Context<'ctx>,
        schedule: &mut OriginalMmqCopySchedule<'ctx>,
        blob: usize,
        pageable: bool,
    ) -> Result<()> {
        if schedule.host.as_ref().is_some_and(|h| h.buffer_bytes() < blob) {
            // a larger blob than the buffers: every earlier DMA from them was drained with its layer
            let mut old = schedule.host.take().ok_or(Error::ContextPoisoned)?;
            old.close()?;
            for event in schedule.host_events.drain(..) {
                event.close()?;
            }
        }
        if schedule.host.is_none() {
            Self::create_host_stage(context, schedule, blob, pageable)?;
        }
        Ok(())
    }

    fn create_host_stage(
        context: &'ctx Context<'ctx>,
        schedule: &mut OriginalMmqCopySchedule<'ctx>,
        blob: usize,
        pageable: bool,
    ) -> Result<()> {
        let guard = context.enter()?;
        let created = HostStage::new(blob, pageable);
        let pop = guard.finish();
        let host = match (created, pop) {
            (Ok(host), Ok(())) => host,
            (Err(e), _) | (Ok(_), Err(e)) => return Err(e),
        };
        for _ in 0..host.ring() {
            schedule.host_events.push(context.original_gpu_event(OriginalEventKind::Completion)?);
        }
        schedule.host = Some(host);
        Ok(())
    }
}
