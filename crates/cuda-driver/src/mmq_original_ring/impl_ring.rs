//! Moved out of the parent module by STRA-338: impl Ring.

#[allow(unused_imports)]
use super::*;

impl<'read, 'ctx> Ring<'read, 'ctx> {
    pub(in super::super) fn new(
        context: &'ctx Context<'ctx>,
        read: &'read crate::OriginalDeviceGrRead<'_, '_, 'ctx>,
        layer: usize,
        schedule: &'read mut OriginalMmqCopySchedule<'ctx>,
        bank: Rc<crate::MappedExpertBank<'ctx>>,
        formats: [MmqFormat; 3],
        spans: &'read [[ResidentExpertBankSpan; 3]],
        groups: usize,
    ) -> Result<Self> {
        if !read.context_matches(context)
            || !bank.cache_context_matches(context)
            || layer >= 48
            || spans.is_empty()
            || spans.len() > 512
            || groups != spans.len().div_ceil(16)
            || formats[0] != formats[1]
            || !FORMATS[..5].contains(&formats[0])
            || !FORMATS[5..].contains(&formats[2])
        {
            return Err(Error::InvalidProjectionShape);
        }
        let gu = formats[0].layout(1)?.raw_weight;
        let down = formats[2].layout(1)?.raw_weight;
        let blob = gu
            .checked_mul(2)
            .and_then(|n| n.checked_add(down))
            .ok_or(Error::InvalidSize)?;
        let admitted: &dyn RingArena = read;
        let count = admitted.stage_slots()?;
        schedule.validate_context(context)?;
        if schedule.ring_slots() != count {
            return Err(Error::InvalidProjectionShape);
        }
        let mut owner = Self {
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
            submitted: false,
            drained: false,
            closed: false,
        };
        let result = (|| {
            owner
                .slots
                .try_reserve_exact(count)
                .map_err(|_| Error::HostAllocation)?;
            owner
                .sources
                .try_reserve_exact(spans.len())
                .map_err(|_| Error::HostAllocation)?;
            owner
                .commands
                .try_reserve_exact(COMMAND_CAP)
                .map_err(|_| Error::HostAllocation)?;
            owner
                .flags
                .try_reserve_exact(groups * 16)
                .map_err(|_| Error::HostAllocation)?;
            owner.flags.resize(groups * 16, 0);
            // Includes actual fixed ABI storage conservatively (<=512B each),
            // plus actual vector capacities; no second unbounded launch list.
            if owner
                .metadata_bytes()?
                .checked_add(owner.schedule.metadata_bytes()?)
                .and_then(|n| n.checked_add(owner.schedule.host_metadata_outside))
                .is_none_or(|n| n > 16 * 1024 * 1024)
            {
                return Err(Error::BudgetExceeded);
            }
            for index in 0..count {
                let (h, n) = admitted.stage_span(index)?;
                if n < blob {
                    return Err(Error::InvalidSize);
                }
                h.validate_projection_extent(n, 256)?;
                for slot in &owner.slots {
                    if h.overlaps(n, slot.span, slot.bytes) {
                        return Err(Error::OutputAliasesInput);
                    }
                }
                for role in 0..TMP {
                    let (a, n) = GroupArena::span(read, role)?;
                    if h.overlaps(blob, a, n) {
                        return Err(Error::OutputAliasesInput);
                    }
                }
                owner.slots.push(Slot {
                    span: h,
                    bytes: n,
                    live: false,
                    gathered: false,
                });
            }
            let bank = owner.bank.as_ref().ok_or(Error::ContextPoisoned)?;
            for (i, spans) in spans.iter().enumerate() {
                if !bank.eligible(spans)
                    || !matches!(spans[0].role(),TensorRole::Layer{layer:l,..} if usize::from(l)==layer)
                    || i > 0 && spans[0].expert() <= owner.sources[i - 1].spans[0].expert()
                {
                    return Err(Error::InvalidProjectionShape);
                }
                for (role, span) in spans.iter().enumerate() {
                    let actual = bank.cache_source(span)?;
                    if span.raw_kind() != kind(formats[role])
                        || actual.len() != if role < 2 { gu } else { down }
                    {
                        return Err(Error::InvalidProjectionShape);
                    }
                }
                let resident = admitted
                    .cache_span(layer, spans[0].expert() as usize)?
                    .map(|(h, n)| {
                        if n < blob {
                            return Err(Error::InvalidSize);
                        }
                        Ok([
                            h.checked_subspan(n, 0, gu)?,
                            h.checked_subspan(n, gu, gu)?,
                            h.checked_subspan(n, gu * 2, down)?,
                        ])
                    })
                    .transpose()?;
                owner.sources.push(Source {
                    spans,
                    resident,
                    slot: None,
                    job: None,
                    entry: None,
                    dest: None,
                });
            }
            // With an active chunk stream for this layer, every non-resident expert is the stream's entry.
            if let Some(stream) = owner.schedule.stream.as_ref() {
                if stream.next_layer_is(layer as u8) {
                    for source in &mut owner.sources {
                        if source.resident.is_some() {
                            continue;
                        }
                        let entry = stream
                            .entry(layer as u8, source.spans[0].expert())
                            .ok_or(Error::InvalidProjectionShape)?;
                        // the stream copies exactly the bytes this span names
                        if !stream.entry_matches(entry, [
                            bank.cache_source(&source.spans[0])?,
                            bank.cache_source(&source.spans[1])?,
                            bank.cache_source(&source.spans[2])?,
                        ]) {
                            return Err(Error::InvalidProjectionShape);
                        }
                        source.entry = Some(entry);
                    }
                    owner.streamed = true;
                } else {
                    return Err(Error::InvalidProjectionShape);
                }
            }
            // Experts not page-locked (a pageable bank) are copied by the host stager's helpers into page-locked
            // buffers, in launch order, ahead of their DMAs.
            let mut jobs = Vec::new();
            for source in &mut owner.sources {
                if source.resident.is_none() && source.entry.is_none() && bank.host_staged(source.spans) {
                    let mut pieces = [(0usize, 0usize, 0u32); 3];
                    for (role, span) in source.spans.iter().enumerate() {
                        let bytes = bank.cache_source(span)?;
                        pieces[role] = (bytes.as_ptr() as usize, bytes.len(), span.raw_kind());
                    }
                    source.job = Some(jobs.len());
                    jobs.push(Job { pieces, priority: 0 });
                }
            }
            if !jobs.is_empty() {
                let priority = host_stage::layer_priority(layer, jobs.len().saturating_mul(blob));
                for job in &mut jobs {
                    job.priority = priority;
                }
            }
            let charge = groups * 16;
            let required = charge
                .checked_add(128 * 1024 * 1024)
                .ok_or(Error::BudgetExceeded)?;
            if context
                .allocated_bytes()
                .checked_add(required)
                .is_none_or(|n| n > context.budget)
                || context.memory_info()?.0 < required
            {
                return Err(Error::BudgetExceeded);
            }
            owner.status = match owner.schedule.status_pool.take() {
                Some((bytes, buffer)) if bytes >= charge => Some(buffer),
                Some((_, other)) => {
                    other.release()?;
                    Some(context.allocate(charge.max(512))?)
                }
                None => Some(context.allocate(charge.max(512))?),
            };
            // The old input quantization/metadata upload used default stream.
            // Admit that dependency once before starting nonblocking producers.
            context.synchronize()?;
            if !jobs.is_empty() {
                let pageable = owner.bank.as_ref().ok_or(Error::ContextPoisoned)?.pageable();
                let schedule = &mut *owner.schedule;
                if schedule.host.as_ref().is_some_and(|h| h.buffer_bytes() < blob) {
                    // a larger blob than the buffers: every earlier DMA from them was drained with its layer
                    let mut old = schedule.host.take().ok_or(Error::ContextPoisoned)?;
                    old.close()?;
                    for event in schedule.host_events.drain(..) {
                        event.close()?;
                    }
                }
                if schedule.host.is_none() {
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
                }
                schedule.host.as_mut().ok_or(Error::ContextPoisoned)?.start(jobs)?;
                owner.staging = true;
            }
            Ok(())
        })();
        if let Err(primary) = result {
            return combine(Err(primary), owner.close_inner());
        }
        Ok(owner)
    }
    pub(in super::super) fn metadata_bytes(&self) -> Result<usize> {
        self.slots
            .capacity()
            .checked_mul(std::mem::size_of::<Slot>())
            .and_then(|n| n.checked_add(self.sources.capacity() * std::mem::size_of::<Source>()))
            .and_then(|n| {
                n.checked_add(self.commands.capacity() * (std::mem::size_of::<Command>() + 512))
            })
            .and_then(|n| n.checked_add(self.flags.capacity() + std::mem::size_of::<Self>()))
            .ok_or(Error::BudgetExceeded)
    }
    pub(in super::super) fn enqueue(&mut self, command: Command) -> Result<()> {
        if self.closed
            || self.commands.len() == COMMAND_CAP
            || !self.read.matches_context(self.context)
        {
            return Err(Error::InvalidProjectionShape);
        }
        self.commands.push(command);
        self.submitted = true;
        self.drained = false;
        let api = self.schedule.api.as_ref().ok_or(Error::ContextPoisoned)?;
        let command = self.commands.last_mut().ok_or(Error::ContextPoisoned)?;
        let queued = self
            .schedule
            .compute
            .as_mut()
            .ok_or(Error::ContextPoisoned)?
            .with_enqueue(|stream| api.enqueue(command, stream));
        if queued.is_ok() && serialize_ring(Drain::Commands) {
            return self.schedule.compute.as_ref().ok_or(Error::ContextPoisoned)?.synchronize();
        }
        queued
    }
    pub(in super::super) fn flag(&self, group: usize, stage: usize) -> Result<ffi::BufferHandle> {
        if stage >= 4 {
            return Err(Error::InvalidProjectionShape);
        }
        let b = self.status.as_ref().ok_or(Error::ContextPoisoned)?;
        b.handle.ok_or(Error::ContextPoisoned)?.checked_subspan(
            b.bytes,
            group
                .checked_mul(16)
                .and_then(|n| n.checked_add(stage * 4))
                .ok_or(Error::InvalidSize)?,
            4,
        )
    }
    pub(in super::super) fn stage_one(&mut self, index: usize, formats: [MmqFormat; 3]) -> Result<()> {
        let source = self
            .sources
            .get(index)
            .ok_or(Error::InvalidProjectionShape)?;
        if source.resident.is_some() || source.entry.is_some() {
            return Ok(());
        }
        if source.slot.is_some() {
            return Err(Error::InvalidProjectionShape);
        }
        let sl = self.stage_next;
        let next = (sl + 1) % self.slots.len();
        let slot = &mut self.slots[sl];
        let events = &mut self.schedule.events[sl];
        let copy = self.schedule.copy.as_mut().ok_or(Error::ContextPoisoned)?;
        if slot.live {
            if !slot.gathered {
                return Err(Error::InvalidProjectionShape);
            }
            // Re-recorded copied and used events have the same real source
            // streams; the copy stream waits the previous gather before reuse.
            events
                .used
                .as_mut()
                .ok_or(Error::ContextPoisoned)?
                .wait_on(copy)?;
        }
        let bank = self.bank.as_ref().ok_or(Error::ContextPoisoned)?;
        let api = self.schedule.api.as_ref().ok_or(Error::ContextPoisoned)?;
        let gu = formats[0].layout(1)?.raw_weight;
        let down = formats[2].layout(1)?.raw_weight;
        let mut new_dest: Option<[usize; 3]> = None;
        if skip_expert_dma() {
            // EXPERIMENTAL diagnostic only (wrong outputs): no expert bytes move; the slot keeps whatever blob it
            // held, so the ring's compute runs alone. Measures the grouped MMQ cost without the PCIe stream.
        } else if let Some(j) = source.job {
            // prefill.cpp stage_one, unpinned: the stager's page-locked copy (waits only if it is behind), then DMA
            let blob = gu * 2 + down;
            let host = self.schedule.host.as_mut().ok_or(Error::ContextPoisoned)?;
            let host_events = &mut self.schedule.host_events;
            let ring = host.ring();
            let issued = host.issued_count();
            let done = &mut self.stage_done;
            let staged = host.wait(j, blob, || {
                while *done < issued && host_events[*done % ring].query()? {
                    *done += 1;
                }
                Ok(*done)
            })?;
            let destination = slot.span.checked_subspan(slot.bytes, 0, blob)?;
            self.submitted = true;
            self.drained = false;
            copy.with_enqueue(|stream| api.copy_registered(destination, staged, stream))?;
            host_events[j % ring].record(copy)?;
            host.issued(j);
        } else {
        // page-aligned supersets, side by side in the slot at page offsets (registered banks; falls back when they do not fit)
        let aligned = if !bank.pageable() && crate::mapped_expert_bank::aligned_copy_enabled() {
            let mut parts: [(&[u8], usize, usize); 3] = [(&[], 0, 0); 3];
            let mut off = 0usize;
            for (i, part) in parts.iter_mut().enumerate() {
                let (superset, lead) = bank.cache_source_aligned(&source.spans[i])?;
                *part = (superset, lead, off);
                off += superset.len().div_ceil(4096) * 4096;
            }
            (off <= slot.bytes).then_some(parts)
        } else {
            None
        };
        if let Some(parts) = aligned {
            self.submitted = true;
            self.drained = false;
            copy.with_enqueue(|stream| {
                for (superset, _, off) in parts {
                    api.copy_registered(slot.span.checked_subspan(slot.bytes, off, superset.len())?, superset, stream)?;
                }
                Ok(())
            })?;
            new_dest = Some([parts[0].2 + parts[0].1, parts[1].2 + parts[1].1, parts[2].2 + parts[2].1]);
        } else {
        let sources = [
            bank.cache_source(&source.spans[0])?,
            bank.cache_source(&source.spans[1])?,
            bank.cache_source(&source.spans[2])?,
        ];
        let destinations = [
            slot.span.checked_subspan(slot.bytes, 0, gu)?,
            slot.span.checked_subspan(slot.bytes, gu, gu)?,
            slot.span.checked_subspan(slot.bytes, gu * 2, down)?,
        ];
        self.submitted = true;
        self.drained = false;
        copy.with_enqueue(|stream| {
            // Physical role-major bank layout requires three H2Ds. Same source
            // bytes and literal blob G/U/D layout; no decode/conversion/copy tmp.
            for (destination, source) in destinations.into_iter().zip(sources) {
                // one copy per registered/unregistered piece (`MappedExpertBank::copy_pieces`)
                for (offset, bytes) in bank.copy_pieces(source) {
                    api.copy_registered(
                        destination.checked_subspan(source.len(), offset, bytes)?,
                        &source[offset..offset + bytes],
                        stream,
                    )?;
                }
            }
            Ok(())
        })?;
        }
        }
        events
            .copied
            .as_mut()
            .ok_or(Error::ContextPoisoned)?
            .record(copy)?;
        if serialize_ring(Drain::Copies) {
            copy.synchronize()?;
        }
        slot.live = true;
        slot.gathered = false;
        self.sources[index].slot = Some(sl);
        self.sources[index].dest = new_dest;
        self.stage_next = next;
        Ok(())
    }
    pub(in super::super) fn gather(
        &mut self,
        index: usize,
        formats: [MmqFormat; 3],
        f: ffi::FunctionHandle,
        gate_up: ffi::BufferHandle,
        down_out: ffi::BufferHandle,
    ) -> Result<()> {
        let source = self
            .sources
            .get(index)
            .ok_or(Error::InvalidProjectionShape)?;
        let gu = formats[0].layout(1)?.raw_weight;
        let down = formats[2].layout(1)?.raw_weight;
        let sl = source.slot;
        let entry = source.entry;
        let dest = source.dest;
        let raw = if let Some(raw) = source.resident {
            raw
        } else if let Some(k) = entry {
            // the chunk stream's copy of entry k (the compute stream waits for it)
            let schedule = &mut *self.schedule;
            let stream = schedule.stream.as_mut().ok_or(Error::ContextPoisoned)?;
            let at = stream.entry_at(k)?;
            let (span, bytes) = schedule
                .compute
                .as_mut()
                .ok_or(Error::ContextPoisoned)?
                .with_enqueue(|s| stream.acquire(k, s))?;
            [
                span.checked_subspan(bytes, at[0], gu)?,
                span.checked_subspan(bytes, at[1], gu)?,
                span.checked_subspan(bytes, at[2], down)?,
            ]
        } else {
            let sl = sl.ok_or(Error::InvalidProjectionShape)?;
            let slot = &mut self.slots[sl];
            let events = &mut self.schedule.events[sl];
            if !slot.live || slot.gathered {
                return Err(Error::InvalidProjectionShape);
            }
            events
                .copied
                .as_mut()
                .ok_or(Error::ContextPoisoned)?
                .wait_on(
                    self.schedule
                        .compute
                        .as_ref()
                        .ok_or(Error::ContextPoisoned)?,
                )?;
            let at = dest.unwrap_or([0, gu, gu * 2]);
            [
                slot.span.checked_subspan(slot.bytes, at[0], gu)?,
                slot.span.checked_subspan(slot.bytes, at[1], gu)?,
                slot.span.checked_subspan(slot.bytes, at[2], down)?,
            ]
        };
        // Destination checks are closed to actual group-bank ranges. All source
        // buffers/arena slots were pre-admitted, and are held by this owner.
        gate_up.validate_projection_extent(gu * 2, 16)?;
        down_out.validate_projection_extent(down, 16)?;
        if gate_up.overlaps(gu * 2, down_out, down) {
            return Err(Error::OutputAliasesInput);
        }
        for (i, h) in raw.iter().enumerate() {
            let n = if i < 2 { gu } else { down };
            if h.overlaps(n, gate_up, gu * 2) || h.overlaps(n, down_out, down) {
                return Err(Error::OutputAliasesInput);
            }
        }
        self.enqueue(Command::Gather(
            f,
            ((gu * 2 + down) / 16) as u32,
            ffi::MmqOriginalGatherArguments::new(raw, gate_up, down_out, gu, down),
        ))?;
        if let Some(k) = entry {
            let schedule = &mut *self.schedule;
            let stream = schedule.stream.as_mut().ok_or(Error::ContextPoisoned)?;
            schedule
                .compute
                .as_mut()
                .ok_or(Error::ContextPoisoned)?
                .with_enqueue(|s| stream.consumed(k, s))?;
        }
        if let Some(sl) = sl {
            let slot = &mut self.slots[sl];
            let events = &mut self.schedule.events[sl];
            events.used.as_mut().ok_or(Error::ContextPoisoned)?.record(
                self.schedule
                    .compute
                    .as_ref()
                    .ok_or(Error::ContextPoisoned)?,
            )?;
            slot.gathered = true;
        }
        Ok(())
    }
    /// Every status is copied only after BOTH real streams drain. Numeric
    /// refusal remains stage/group ordered; later transport failure is primary.
    pub(in super::super) fn finish_statuses(&mut self) -> Result<&[u8]> {
        if self.streamed {
            // release the layer's unrouted stream entries (in order) and hand the stream to the next layer
            let layer = self.layer;
            let schedule = &mut *self.schedule;
            let stream = schedule.stream.as_mut().ok_or(Error::ContextPoisoned)?;
            schedule
                .compute
                .as_mut()
                .ok_or(Error::ContextPoisoned)?
                .with_enqueue(|s| stream.finish_layer(layer, s))?;
            self.streamed = false;
        }
        self.drain()?;
        let status = self.status.as_ref().ok_or(Error::ContextPoisoned)?;
        let guard = self.context.enter()?;
        let copy = self.context.driver.api.copy_to(
            status.handle.ok_or(Error::ContextPoisoned)?,
            &mut self.flags,
        );
        let sync = self.context.driver.api.synchronize();
        let pop = guard.finish();
        if copy.is_err() || sync.is_err() || pop.is_err() {
            self.context.poison();
            self.context.retain_driver();
        }
        combine(combine(copy, sync), pop)?;
        Ok(&self.flags)
    }
    pub(super) fn drain(&mut self) -> Result<()> {
        if self.drained {
            return Ok(());
        }
        // Do not short-circuit the second producer on a first drain failure.
        // With the chunk's expert stream active the copy stream carries the NEXT layers' copies: this layer's own
        // were waited for on the compute stream (the `copied` events) and its gathers are drained below.
        let copy = if self.schedule.stream.is_some() {
            Ok(())
        } else {
            self.schedule.copy.as_ref().map_or(Ok(()), OriginalGpuStream::synchronize)
        };
        let compute = self
            .schedule
            .compute
            .as_ref()
            .map_or(Ok(()), OriginalGpuStream::synchronize);
        let result = combine(copy, compute);
        self.drained = result.is_ok();
        if result.is_err() {
            self.schedule.failed = true;
        }
        result
    }
    pub(in super::super) fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    pub(super) fn close_inner(&mut self) -> Result<()> {
        if self.closed {
            return Ok(());
        }
        self.closed = true;
        if self.streamed {
            // a layer that did not finish leaves the stream unusable: stop its issuer now (the owner ends it)
            if let Some(stream) = self.schedule.stream.as_mut() {
                let _ = stream.stop();
            }
            self.streamed = false;
        }
        // no stager helper reads the bank after this
        if self.staging {
            if let Some(host) = self.schedule.host.as_mut() {
                host.finish();
            }
            self.staging = false;
        }
        let mut result = if self.submitted { self.drain() } else { Ok(()) };
        if self.context.is_poisoned() || result.is_err() {
            self.context.poison();
            self.context.retain_driver();
            // Retain actual registered-bank lease and all actual command ABI,
            // not merely a charge/ready bit. Context retains arena VRAM itself.
            if let Some(bank) = self.bank.take() {
                std::mem::forget(bank);
            }
            self.schedule.failed = true;
            if let Some(api) = self.schedule.api.take() {
                std::mem::forget(api);
            }
            std::mem::forget(std::mem::take(&mut self.sources));
            std::mem::forget(std::mem::take(&mut self.commands));
            std::mem::forget(std::mem::take(&mut self.flags));
        } else {
            self.commands.clear();
            self.sources.clear();
            self.bank.take();
        }
        if let Some(status) = self.status.take() {
            if result.is_ok() && self.drained && !self.context.is_poisoned() && !self.schedule.closed {
                // kept for the next layer (the words are zeroed on the device before each group's use)
                let charge = status.bytes;
                if let Some((_, old)) = self.schedule.status_pool.replace((charge, status)) {
                    result = combine(result, old.release());
                }
            } else {
                result = combine(result, status.release());
            }
        }
        result
    }
}
