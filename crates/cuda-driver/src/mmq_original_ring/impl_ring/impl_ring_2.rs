//! Moved out of the parent module by STRA-338: impl Ring.

#[allow(unused_imports)]
use super::*;


impl<'read, 'ctx> Ring<'read, 'ctx> {
    pub(in super::super::super) fn new(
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
}
