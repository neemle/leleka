//! Gather and finish side of the copy Ring: gathers a staged expert slot into the group bank on the compute stream,
//! records the slot as used, releases a layer stream entry, and copies status words after both streams drain.

use super::{Command, DeviceBuffer, Error, GatherDest, MmqFormat, OriginalGpuStream, Result, Ring, combine, ffi};
use crate::ring_prefetch::RingRefusal;

impl<'read, 'ctx> Ring<'read, 'ctx> {
    pub(in super::super::super) fn gather(
        &mut self,
        index: usize,
        formats: [MmqFormat; 3],
        f: ffi::FunctionHandle,
        dest: GatherDest,
    ) -> Result<()> {
        let GatherDest { gate_up, down_out } = dest;
        let source = self
            .sources
            .get(index)
            .ok_or_else(|| self.traced("gather.no_source", index, Error::InvalidProjectionShape))?;
        let gu = formats[0].layout(1)?.raw_weight;
        let down = formats[2].layout(1)?.raw_weight;
        let (sl, entry, dest, resident) = (source.slot, source.entry, source.dest, source.resident);
        let raw = if let Some(raw) = resident {
            raw
        } else if let Some(k) = entry {
            self.gather_streamed(k, (gu, down))?
        } else {
            self.gather_slot(sl, dest, (gu, down)).map_err(|e| self.traced("gather.slot", index, e))?
        };
        Self::check_gather_destination(raw, (gate_up, down_out), (gu, down))?;
        self.enqueue(Command::Gather(
            f,
            ((gu * 2 + down) / 16) as u32,
            ffi::MmqOriginalGatherArguments::new(raw, gate_up, down_out, gu, down),
        ))?;
        self.after_gather(entry, sl)
    }
    /// The chunk stream's copy of entry `k` (the compute stream waits for it).
    fn gather_streamed(&mut self, k: usize, (gu, down): (usize, usize)) -> Result<[ffi::BufferHandle; 3]> {
        let schedule = &mut *self.schedule;
        let stream = schedule.stream.as_mut().ok_or(Error::ContextPoisoned)?;
        let at = stream.entry_at(k)?;
        let (span, bytes) =
            schedule.compute.as_mut().ok_or(Error::ContextPoisoned)?.with_enqueue(|s| stream.acquire(k, s))?;
        Ok([
            span.checked_subspan(bytes, at[0], gu)?,
            span.checked_subspan(bytes, at[1], gu)?,
            span.checked_subspan(bytes, at[2], down)?,
        ])
    }
    /// The staged ring slot of the source, once its copy is waited for on the compute stream.
    fn gather_slot(
        &mut self,
        sl: Option<usize>,
        dest: Option<[usize; 3]>,
        (gu, down): (usize, usize),
    ) -> Result<[ffi::BufferHandle; 3]> {
        let sl = sl.ok_or_else(|| self.refuse(RingRefusal::GatherNoSlot, usize::MAX))?;
        if let Err(refusal) = self.slots[sl].state.check_gather() {
            return Err(self.refuse(refusal, sl));
        }
        let slot = &self.slots[sl];
        let events = &mut self.schedule.events[sl];
        events
            .copied
            .as_mut()
            .ok_or(Error::ContextPoisoned)?
            .wait_on(self.schedule.compute.as_ref().ok_or(Error::ContextPoisoned)?)?;
        let at = dest.unwrap_or([0, gu, gu * 2]);
        Ok([
            slot.span.checked_subspan(slot.bytes, at[0], gu)?,
            slot.span.checked_subspan(slot.bytes, at[1], gu)?,
            slot.span.checked_subspan(slot.bytes, at[2], down)?,
        ])
    }
    /// Destination checks are closed to actual group-bank ranges. All source
    /// buffers/arena slots were pre-admitted, and are held by this owner.
    fn check_gather_destination(
        raw: [ffi::BufferHandle; 3],
        (gate_up, down_out): (ffi::BufferHandle, ffi::BufferHandle),
        (gu, down): (usize, usize),
    ) -> Result<()> {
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
        Ok(())
    }
    /// Mark the stream entry consumed and record the slot's `used` event.
    fn after_gather(&mut self, entry: Option<usize>, sl: Option<usize>) -> Result<()> {
        if let Some(k) = entry {
            let schedule = &mut *self.schedule;
            let stream = schedule.stream.as_mut().ok_or(Error::ContextPoisoned)?;
            schedule.compute.as_mut().ok_or(Error::ContextPoisoned)?.with_enqueue(|s| stream.consumed(k, s))?;
        }
        if let Some(sl) = sl {
            let slot = &mut self.slots[sl];
            let events = &mut self.schedule.events[sl];
            events
                .used
                .as_mut()
                .ok_or(Error::ContextPoisoned)?
                .record(self.schedule.compute.as_ref().ok_or(Error::ContextPoisoned)?)?;
            if slot.state.gathered() {
                self.reserved -= 1;
            }
        }
        Ok(())
    }
    /// Every status is copied only after BOTH real streams drain. Numeric
    /// refusal remains stage/group ordered; later transport failure is primary.
    pub(in super::super::super) fn finish_statuses(&mut self) -> Result<&[u8]> {
        if self.streamed {
            self.finish_stream_layer()?;
        }
        self.drain()?;
        self.copy_statuses()?;
        Ok(&self.flags)
    }
    /// Release the layer's unrouted stream entries (in order) and hand the stream to the next layer.
    fn finish_stream_layer(&mut self) -> Result<()> {
        let layer = self.layer;
        let schedule = &mut *self.schedule;
        let stream = schedule.stream.as_mut().ok_or(Error::ContextPoisoned)?;
        schedule.compute.as_mut().ok_or(Error::ContextPoisoned)?.with_enqueue(|s| stream.finish_layer(layer, s))?;
        self.streamed = false;
        Ok(())
    }
    /// The status words copied to the host under one context entry and one synchronization.
    fn copy_statuses(&mut self) -> Result<()> {
        let status = self.status.as_ref().ok_or(Error::ContextPoisoned)?;
        let guard = self.context.enter()?;
        let copy = self.context.driver.api.copy_to(status.handle.ok_or(Error::ContextPoisoned)?, &mut self.flags);
        let sync = self.context.driver.api.synchronize();
        let pop = guard.finish();
        if copy.is_err() || sync.is_err() || pop.is_err() {
            self.context.poison();
            self.context.retain_driver();
        }
        combine(combine(copy, sync), pop)
    }
    pub(in super::super) fn drain(&mut self) -> Result<()> {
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
        let compute = self.schedule.compute.as_ref().map_or(Ok(()), OriginalGpuStream::synchronize);
        let result = combine(copy, compute);
        self.drained = result.is_ok();
        if result.is_err() {
            self.schedule.failed = true;
        }
        result
    }
    pub(in super::super::super) fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    pub(in super::super) fn close_inner(&mut self) -> Result<()> {
        if self.closed {
            return Ok(());
        }
        self.closed = true;
        self.stop_helpers();
        let mut result = if self.submitted { self.drain() } else { Ok(()) };
        if self.context.is_poisoned() || result.is_err() {
            self.retain_failed();
        } else {
            self.commands.clear();
            self.sources.clear();
            self.bank.take();
        }
        if let Some(status) = self.status.take() {
            result = self.recycle_status(result, status);
        }
        result
    }
    fn stop_helpers(&mut self) {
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
    }
    fn retain_failed(&mut self) {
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
    }
    fn recycle_status(&mut self, mut result: Result<()>, status: DeviceBuffer<'ctx>) -> Result<()> {
        if result.is_ok() && self.drained && !self.context.is_poisoned() && !self.schedule.closed {
            // kept for the next layer (the words are zeroed on the device before each group's use)
            let charge = status.bytes;
            if let Some((_, old)) = self.schedule.status_pool.replace((charge, status)) {
                result = combine(result, old.release());
            }
        } else {
            result = combine(result, status.release());
        }
        result
    }
}
