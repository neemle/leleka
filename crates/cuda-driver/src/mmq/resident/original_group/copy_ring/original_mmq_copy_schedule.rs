//! Public control of the OriginalMmqCopySchedule: begin and end the prompt-chunk expert stream, metadata byte
//! accounting, context validation, and the ordered close of host stage, events and streams after a failure.

use super::{
    ChunkStream, Context, Error, Events, OriginalGpuStream, OriginalMmqCopySchedule, Rc, Result, combine,
};
// used only with some cargo features or targets of this crate
use super::ffi;
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
use super::{StreamEntry, chunk_stream};

#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
mod stream_start;
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
use stream_start::StreamPlan;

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
        // the stream owns the stage slots from here: a ring prefetch no ring took is drained and dropped
        self.cancel_ring_prefetch()?;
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
        self.stream_launch(api, bank, StreamPlan { first, ring, entries, targets }, events)
    }
    /// End the chunk's expert stream: stop and join the issuer, drain the copy and compute streams, release the
    /// raw events. Idempotent; a failure poisons the schedule. A ring prefetch no ring took is dropped first (its
    /// copies drained), so no copy outlives the chunk's row lease.
    pub fn end_prompt_stream(&mut self) -> Result<()> {
        let cancelled = self.cancel_ring_prefetch();
        let Some(stream) = self.stream.take() else { return cancelled };
        combine(cancelled, self.end_stream(stream))
    }

    fn end_stream(&mut self, mut stream: ChunkStream) -> Result<()> {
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
