//! Literal Original ordinary-walk copy ring, prefill.cpp1693–1830. The actual
//! arena row loan, registered source bank and all stable ABI owners outlive work.
use super::*;
use crate::ffi::original_enqueue::{Api, Command};
use crate::original_gpu_schedule::{
    OriginalEventKind, OriginalGpuEvent, OriginalGpuStream, OriginalStreamKind,
};
use leleka_model_format::qwen4exp::{ResidentExpertBankSpan, TensorRole};
use std::rc::Rc;
#[path = "mmq_original_host_stage.rs"]
mod host_stage;
/// `LELEKA_PREFILL_DIAG_SKIP_EXPERT_DMA=1` (EXPERIMENTAL, diagnostic, wrong outputs): the copy ring issues no
/// expert copies, so a profile shows the ring's compute alone. Never set in serving.
fn skip_expert_dma() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LELEKA_PREFILL_DIAG_SKIP_EXPERT_DMA").is_some_and(|v| v == "1"))
}
use host_stage::{HostStage, Job};
const COMMAND_CAP: usize = 2048;
trait RingArena: GroupArena {
    fn stage_slots(&self) -> Result<usize>;
    fn stage_span(&self, index: usize) -> Result<(ffi::BufferHandle, usize)>;
    fn cache_span(&self, layer: usize, expert: usize)
    -> Result<Option<(ffi::BufferHandle, usize)>>;
    fn matches_context(&self, c: &Context<'_>) -> bool;
}
impl RingArena for crate::OriginalDeviceGrRead<'_, '_, '_> {
    fn stage_slots(&self) -> Result<usize> {
        self.lease().copy_ring_slots()
    }
    fn stage_span(&self, index: usize) -> Result<(ffi::BufferHandle, usize)> {
        self.lease().copy_ring_span(index)
    }
    fn cache_span(&self, l: usize, e: usize) -> Result<Option<(ffi::BufferHandle, usize)>> {
        self.lease().cache_expert_span(l, e)
    }
    fn matches_context(&self, c: &Context<'_>) -> bool {
        self.context_matches(c) && !self.lease().is_failed()
    }
}
struct Slot {
    span: ffi::BufferHandle,
    bytes: usize,
    live: bool,
    gathered: bool,
}
struct Events<'ctx> {
    copied: Option<OriginalGpuEvent<'ctx>>,
    used: Option<OriginalGpuEvent<'ctx>>,
}
/// Persistent Original Prefill copy/compute streams and copied/used event arrays.
/// The caller supplies the actual physical arena's ring count, not a guessed
/// device/queue capacity. Its exclusive borrow spans every whole layer drain.
pub struct OriginalMmqCopySchedule<'ctx> {
    context: &'ctx Context<'ctx>,
    api: Option<Rc<Api>>,
    copy: Option<OriginalGpuStream<'ctx>>,
    compute: Option<OriginalGpuStream<'ctx>>,
    events: Vec<Events<'ctx>>,
    failed: bool,
    closed: bool,
    host_metadata_outside: usize,
    /// prefill.cpp's `Stager` for experts that are not page-locked (a pageable, file-mapped bank): created on
    /// first use, with one completion event per page-locked buffer.
    host: Option<HostStage>,
    host_events: Vec<OriginalGpuEvent<'ctx>>,
}
impl Context<'_> {
    pub fn original_mmq_copy_schedule(&self, slots: usize) -> Result<OriginalMmqCopySchedule<'_>> {
        if !(8..=512).contains(&slots) {
            return Err(Error::InvalidProjectionShape);
        }
        if self.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        let mut owner = OriginalMmqCopySchedule {
            context: self,
            api: None,
            copy: None,
            compute: None,
            events: Vec::new(),
            failed: false,
            closed: false,
            host_metadata_outside: 0,
            host: None,
            host_events: Vec::new(),
        };
        let result = (|| {
            owner
                .events
                .try_reserve_exact(slots)
                .map_err(|_| Error::HostAllocation)?;
            if owner.metadata_bytes()? > 16 * 1024 * 1024 {
                return Err(Error::BudgetExceeded);
            }
            owner.api = Some(Rc::new(Api::load()?));
            owner.copy = Some(self.original_gpu_stream(OriginalStreamKind::NonBlocking)?);
            owner.compute = Some(self.original_gpu_stream(OriginalStreamKind::NonBlocking)?);
            for _ in 0..slots {
                owner.events.push(Events {
                    copied: None,
                    used: None,
                });
                let e = owner.events.last_mut().ok_or(Error::ContextPoisoned)?;
                e.copied = Some(self.original_gpu_event(OriginalEventKind::Completion)?);
                e.used = Some(self.original_gpu_event(OriginalEventKind::Completion)?);
            }
            // Opaque driver stream/event residency is not called zero bytes;
            // physical headroom is queried after creation before profile fills.
            if self
                .allocated_bytes()
                .checked_add(128 * 1024 * 1024)
                .is_none_or(|n| n > self.budget)
                || self.memory_info()?.0 < 128 * 1024 * 1024
            {
                return Err(Error::BudgetExceeded);
            }
            Ok(())
        })();
        if let Err(primary) = result {
            return combine(Err(primary), owner.close_inner());
        }
        Ok(owner)
    }
}
impl OriginalMmqCopySchedule<'_> {
    /// Byte accounting only: the real caller computes retained bank, source
    /// vector and current router-layer capacities before this exclusive loan.
    pub fn retain_host_metadata_charge(&mut self, bytes: usize) -> Result<()> {
        if self.is_failed() {
            return Err(Error::ContextPoisoned);
        }
        if self
            .metadata_bytes()?
            .checked_add(bytes)
            .is_none_or(|n| n > 16 << 20)
        {
            return Err(Error::BudgetExceeded);
        }
        self.host_metadata_outside = bytes;
        Ok(())
    }
    pub fn ring_slots(&self) -> usize {
        self.events.len()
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
        self.copy
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .validate_context(c)?;
        self.compute
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .validate_context(c)
    }
    pub fn is_failed(&self) -> bool {
        self.failed || self.closed || self.context.is_poisoned()
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    fn close_inner(&mut self) -> Result<()> {
        if self.closed {
            return Ok(());
        }
        self.closed = true;
        let copy = self
            .copy
            .as_ref()
            .map_or(Ok(()), OriginalGpuStream::synchronize);
        let compute = self
            .compute
            .as_ref()
            .map_or(Ok(()), OriginalGpuStream::synchronize);
        let mut result = combine(copy, compute);
        if let Some(mut host) = self.host.take() {
            if result.is_ok() {
                result = combine(result, host.close());
            } else {
                // a DMA may still read a buffer: keep the allocation and the helpers' state
                std::mem::forget(host);
            }
        }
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
        if let Some(s) = self.copy.take() {
            result = combine(result, s.close());
        }
        if let Some(s) = self.compute.take() {
            result = combine(result, s.close());
        }
        if result.is_err() {
            self.failed = true;
            if let Some(api) = self.api.take() {
                std::mem::forget(api);
            }
        }
        result
    }
}
impl Drop for OriginalMmqCopySchedule<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
struct Source<'read> {
    spans: &'read [ResidentExpertBankSpan; 3],
    resident: Option<[ffi::BufferHandle; 3]>,
    slot: Option<usize>,
    /// the host staging job of an expert copied through `HostStage`
    job: Option<usize>,
}
/// Private owner: no external pointer/ready event can manufacture a stage.
/// The actual source Rc prevents unregister/free during H2D or gathered use.
pub(super) struct Ring<'read, 'ctx> {
    context: &'ctx Context<'ctx>,
    read: &'read dyn RingArena,
    bank: Option<Rc<crate::MappedExpertBank<'ctx>>>,
    schedule: &'read mut OriginalMmqCopySchedule<'ctx>,
    slots: Vec<Slot>,
    sources: Vec<Source<'read>>,
    commands: Vec<Command>,
    status: Option<DeviceBuffer<'ctx>>,
    flags: Vec<u8>,
    stage_next: usize,
    /// host staging started for this layer; DMAs of staged jobs known complete (in order)
    staging: bool,
    stage_done: usize,
    submitted: bool,
    drained: bool,
    closed: bool,
}
impl<'read, 'ctx> Ring<'read, 'ctx> {
    pub(super) fn new(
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
                });
            }
            // Experts not page-locked (a pageable bank) are copied by the host stager's helpers into page-locked
            // buffers, in launch order, ahead of their DMAs.
            let mut jobs = Vec::new();
            for source in &mut owner.sources {
                if source.resident.is_none() && bank.host_staged(source.spans) {
                    let mut pieces = [(0usize, 0usize, 0u32); 3];
                    for (role, span) in source.spans.iter().enumerate() {
                        let bytes = bank.cache_source(span)?;
                        pieces[role] = (bytes.as_ptr() as usize, bytes.len(), span.raw_kind());
                    }
                    source.job = Some(jobs.len());
                    jobs.push(Job { pieces });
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
            owner.status = Some(context.allocate(charge)?);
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
    pub(super) fn metadata_bytes(&self) -> Result<usize> {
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
    pub(super) fn enqueue(&mut self, command: Command) -> Result<()> {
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
        self.schedule
            .compute
            .as_mut()
            .ok_or(Error::ContextPoisoned)?
            .with_enqueue(|stream| api.enqueue(command, stream))
    }
    pub(super) fn flag(&self, group: usize, stage: usize) -> Result<ffi::BufferHandle> {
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
    pub(super) fn stage_one(&mut self, index: usize, formats: [MmqFormat; 3]) -> Result<()> {
        let source = self
            .sources
            .get(index)
            .ok_or(Error::InvalidProjectionShape)?;
        if source.resident.is_some() {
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
        events
            .copied
            .as_mut()
            .ok_or(Error::ContextPoisoned)?
            .record(copy)?;
        slot.live = true;
        slot.gathered = false;
        self.sources[index].slot = Some(sl);
        self.stage_next = next;
        Ok(())
    }
    pub(super) fn gather(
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
        let raw = if let Some(raw) = source.resident {
            raw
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
            [
                slot.span.checked_subspan(slot.bytes, 0, gu)?,
                slot.span.checked_subspan(slot.bytes, gu, gu)?,
                slot.span.checked_subspan(slot.bytes, gu * 2, down)?,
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
    pub(super) fn finish_statuses(&mut self) -> Result<&[u8]> {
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
    fn drain(&mut self) -> Result<()> {
        if self.drained {
            return Ok(());
        }
        // Do not short-circuit the second producer on a first drain failure.
        let copy = self
            .schedule
            .copy
            .as_ref()
            .map_or(Ok(()), OriginalGpuStream::synchronize);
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
    pub(super) fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    fn close_inner(&mut self) -> Result<()> {
        if self.closed {
            return Ok(());
        }
        self.closed = true;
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
            result = combine(result, status.release());
        }
        result
    }
}
impl Drop for Ring<'_, '_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
