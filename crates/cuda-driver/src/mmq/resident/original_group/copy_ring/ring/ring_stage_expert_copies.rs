//! Staging side of the copy Ring: copies one expert (gate, up, down) into a ring slot from a registered bank or
//! the host stage, as page-aligned supersets or exact pieces, and records its copied event and PCIe profile.

use super::{
    Api, COMMAND_CAP, Command, Drain, Error, MmqFormat, OriginalGpuEvent, OriginalGpuStream, ResidentExpertBankSpan,
    Result, Ring, Slot, Source, ffi, serialize_ring, skip_expert_dma,
};

impl<'read, 'ctx> Ring<'read, 'ctx> {
    pub(in super::super::super) fn metadata_bytes(&self) -> Result<usize> {
        self.slots
            .capacity()
            .checked_mul(std::mem::size_of::<Slot>())
            .and_then(|n| n.checked_add(self.sources.capacity() * std::mem::size_of::<Source>()))
            .and_then(|n| n.checked_add(self.commands.capacity() * (std::mem::size_of::<Command>() + 512)))
            .and_then(|n| n.checked_add(self.flags.capacity() + std::mem::size_of::<Self>()))
            .ok_or(Error::BudgetExceeded)
    }
    pub(in super::super::super) fn enqueue(&mut self, command: Command) -> Result<()> {
        if self.closed || self.commands.len() == COMMAND_CAP || !self.read.matches_context(self.context) {
            return Err(self.traced(
                "enqueue.closed_full_or_context",
                self.commands.len(),
                Error::InvalidProjectionShape,
            ));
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
    pub(in super::super::super) fn flag(&self, group: usize, stage: usize) -> Result<ffi::BufferHandle> {
        if stage >= 4 {
            return Err(Error::InvalidProjectionShape);
        }
        let b = self.status.as_ref().ok_or(Error::ContextPoisoned)?;
        b.handle.ok_or(Error::ContextPoisoned)?.checked_subspan(
            b.bytes,
            group.checked_mul(16).and_then(|n| n.checked_add(stage * 4)).ok_or(Error::InvalidSize)?,
            4,
        )
    }
    pub(in super::super::super) fn stage_one(&mut self, index: usize, formats: [MmqFormat; 3]) -> Result<()> {
        if index >= self.sources.len() {
            return Err(self.traced("stage.no_source", index, Error::InvalidProjectionShape));
        }
        if !self.stage_needed(index).map_err(|r| self.refuse(r, index))? {
            return Ok(());
        }
        let sl = self.stage_target().map_err(|r| self.refuse(r, index))?;
        let next = (sl + 1) % self.slots.len();
        self.stage_wait_slot(sl)?;
        let new_dest = self.stage_copy(index, sl, formats)?;
        profile_copied(formats)?;
        self.stage_record(index, sl, new_dest)?;
        self.stage_next = next;
        Ok(())
    }

    /// A live slot is reused only after its gather (`stage_target` refused an ungathered one); the copy stream waits
    /// the previous gather.
    fn stage_wait_slot(&mut self, sl: usize) -> Result<()> {
        let slot = &self.slots[sl];
        let events = &mut self.schedule.events[sl];
        let copy = self.schedule.copy.as_mut().ok_or(Error::ContextPoisoned)?;
        if slot.state.live {
            // Re-recorded copied and used events have the same real source
            // streams; the copy stream waits the previous gather before reuse.
            events.used.as_mut().ok_or(Error::ContextPoisoned)?.wait_on(copy)?;
        }
        Ok(())
    }

    /// Copies the expert into slot `sl`; returns the page-aligned lead offsets when the aligned supersets were used.
    fn stage_copy(&mut self, index: usize, sl: usize, formats: [MmqFormat; 3]) -> Result<Option<[usize; 3]>> {
        self.bank.as_ref().ok_or(Error::ContextPoisoned)?;
        self.schedule.api.as_ref().ok_or(Error::ContextPoisoned)?;
        let gu = formats[0].layout(1)?.raw_weight;
        let down = formats[2].layout(1)?.raw_weight;
        if skip_expert_dma() {
            // EXPERIMENTAL diagnostic only (wrong outputs): no expert bytes move; the slot keeps whatever blob it
            // held, so the ring's compute runs alone. Measures the grouped MMQ cost without the PCIe stream.
            return Ok(None);
        }
        if let Some(j) = self.sources[index].job {
            self.stage_copy_job(j, sl, gu * 2 + down)?;
            return Ok(None);
        }
        self.stage_copy_pieces(index, sl, (gu, down))
    }

    /// prefill.cpp stage_one, unpinned: the stager's page-locked copy (waits only if it is behind), then DMA.
    fn stage_copy_job(&mut self, j: usize, sl: usize, blob: usize) -> Result<()> {
        let slot = &self.slots[sl];
        let copy = self.schedule.copy.as_mut().ok_or(Error::ContextPoisoned)?;
        let api = self.schedule.api.as_ref().ok_or(Error::ContextPoisoned)?;
        let host = self.schedule.host.as_mut().ok_or(Error::ContextPoisoned)?;
        let host_events = &mut self.schedule.host_events;
        let ring = host.ring();
        let issued = host.issued_count();
        let done = &mut self.stage_done;
        let staged = host.wait(j, blob, || Self::poll_host_events(host_events, done, (issued, ring)))?;
        let destination = slot.span.checked_subspan(slot.bytes, 0, blob)?;
        self.submitted = true;
        self.drained = false;
        copy.with_enqueue(|stream| api.copy_registered(destination, staged, stream))?;
        host_events[j % ring].record(copy)?;
        host.issued(j);
        Ok(())
    }

    /// Advances `done` over the host-stage DMAs whose completion events have fired.
    fn poll_host_events(
        host_events: &[OriginalGpuEvent<'ctx>],
        done: &mut usize,
        (issued, ring): (usize, usize),
    ) -> Result<usize> {
        while *done < issued && host_events[*done % ring].query()? {
            *done += 1;
        }
        Ok(*done)
    }

    /// Registered-bank copy: page-aligned supersets side by side when they fit the slot, else the exact pieces.
    fn stage_copy_pieces(&mut self, index: usize, sl: usize, (gu, down): (usize, usize)) -> Result<Option<[usize; 3]>> {
        let bank = self.bank.as_ref().ok_or(Error::ContextPoisoned)?;
        let api = self.schedule.api.as_ref().ok_or(Error::ContextPoisoned)?;
        let copy = self.schedule.copy.as_mut().ok_or(Error::ContextPoisoned)?;
        let slot = &self.slots[sl];
        let spans = self.sources[index].spans;
        if let Some(parts) = Self::aligned_parts(bank, spans, slot.bytes)? {
            self.submitted = true;
            self.drained = false;
            Self::copy_aligned(copy, api, slot, &parts)?;
            return Ok(Some([parts[0].2 + parts[0].1, parts[1].2 + parts[1].1, parts[2].2 + parts[2].1]));
        }
        let operands = Self::exact_operands(bank, slot, spans, (gu, down))?;
        self.submitted = true;
        self.drained = false;
        Self::copy_exact(copy, api, bank, operands)?;
        Ok(None)
    }

    /// `(superset, lead, offset)` of the three pieces side by side at page offsets, when they fit `slot_bytes`.
    #[allow(clippy::type_complexity)]
    pub(super) fn aligned_parts<'b>(
        bank: &'b crate::MappedExpertBank<'ctx>,
        spans: &[ResidentExpertBankSpan; 3],
        slot_bytes: usize,
    ) -> Result<Option<[(&'b [u8], usize, usize); 3]>> {
        if bank.pageable() || !crate::mapped_expert_bank::aligned_copy_enabled() {
            return Ok(None);
        }
        let mut parts: [(&[u8], usize, usize); 3] = [(&[], 0, 0); 3];
        let mut off = 0usize;
        for (i, part) in parts.iter_mut().enumerate() {
            let (superset, lead) = bank.cache_source_aligned(&spans[i])?;
            *part = (superset, lead, off);
            off += superset.len().div_ceil(4096) * 4096;
        }
        Ok((off <= slot_bytes).then_some(parts))
    }

    pub(super) fn copy_aligned(
        copy: &mut OriginalGpuStream<'ctx>,
        api: &Api,
        slot: &Slot,
        parts: &[(&[u8], usize, usize); 3],
    ) -> Result<()> {
        copy.with_enqueue(|stream| {
            for (superset, _, off) in parts {
                api.copy_registered(slot.span.checked_subspan(slot.bytes, *off, superset.len())?, superset, stream)?;
            }
            Ok(())
        })
    }

    /// The exact gate, up and down host ranges and their destinations back to back in the slot.
    #[allow(clippy::type_complexity)]
    pub(super) fn exact_operands<'b>(
        bank: &'b crate::MappedExpertBank<'ctx>,
        slot: &Slot,
        spans: &[ResidentExpertBankSpan; 3],
        (gu, down): (usize, usize),
    ) -> Result<([&'b [u8]; 3], [ffi::BufferHandle; 3])> {
        let sources = [bank.cache_source(&spans[0])?, bank.cache_source(&spans[1])?, bank.cache_source(&spans[2])?];
        let destinations = [
            slot.span.checked_subspan(slot.bytes, 0, gu)?,
            slot.span.checked_subspan(slot.bytes, gu, gu)?,
            slot.span.checked_subspan(slot.bytes, gu * 2, down)?,
        ];
        Ok((sources, destinations))
    }

    pub(super) fn copy_exact(
        copy: &mut OriginalGpuStream<'ctx>,
        api: &Api,
        bank: &crate::MappedExpertBank<'ctx>,
        (sources, destinations): ([&[u8]; 3], [ffi::BufferHandle; 3]),
    ) -> Result<()> {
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
        })
    }

    /// Records the copied event, optionally drains the copy stream, and marks the slot and source staged.
    fn stage_record(&mut self, index: usize, sl: usize, new_dest: Option<[usize; 3]>) -> Result<()> {
        let events = &mut self.schedule.events[sl];
        let copy = self.schedule.copy.as_mut().ok_or(Error::ContextPoisoned)?;
        events.copied.as_mut().ok_or(Error::ContextPoisoned)?.record(copy)?;
        if serialize_ring(Drain::Copies) {
            copy.synchronize()?;
        }
        self.slots[sl].state.staged();
        self.sources[index].slot = Some(sl);
        self.sources[index].dest = new_dest;
        Ok(())
    }
}

/// `LELEKA_SERVE_PROFILE`: the count of experts copied over PCIe (the call count of `ring.copied_mb`) and their MB.
fn profile_copied(formats: [MmqFormat; 3]) -> Result<()> {
    if crate::host_profile::enabled() {
        let blob = formats[0].layout(1)?.raw_weight * 2 + formats[2].layout(1)?.raw_weight;
        crate::host_profile::add("ring.copied_mb", blob as f64 / 1e6);
    }
    Ok(())
}
