//! Moved out of the parent module by STRA-338: impl Ring (2).

#[allow(unused_imports)]
use super::*;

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
        let source = self.sources.get(index).ok_or(Error::InvalidProjectionShape)?;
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
            events.used.as_mut().ok_or(Error::ContextPoisoned)?.wait_on(copy)?;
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
                        api.copy_registered(
                            slot.span.checked_subspan(slot.bytes, off, superset.len())?,
                            superset,
                            stream,
                        )?;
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
        events.copied.as_mut().ok_or(Error::ContextPoisoned)?.record(copy)?;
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
}
