//! EXPERIMENTAL prompt copy-ring prefetch (`LELEKA_PREFILL_RING_PREFETCH`, off by default;
//! docs/experiments/ring-prefetch.md): the schedule's half. After a layer's ring has drained, the experts the NEXT
//! layer missed most often in its recent chunks are copied into the next ring's stage slots on the copy stream while
//! the layer's combine and the next mixer run. The next `Ring::new` takes the set (`adopt_prefetch`). The policy comes
//! from the engine's settings; nothing here reads the environment.

use super::ring::{RingPlan, profile_prefetch};
use super::{
    Error, FORMATS, GroupArena, MmqFormat, OriginalGpuStream, OriginalMmqCopySchedule, Rc, ResidentExpertBankSpan,
    Result, Ring, TMP, ffi, skip_expert_dma,
};
use crate::ring_prefetch::{MissHistory, RingPrefetchPolicy};

/// One expert copied ahead into a stage slot.
pub(super) struct PrefetchEntry {
    pub(super) expert: u32,
    pub(super) slot: usize,
    /// the stage slot's `(span, bytes)` at the copy: the adopting ring must see the same arena slot
    pub(super) span: (ffi::BufferHandle, usize),
    /// `(address, length)` of the copied gate, up and down host ranges
    pub(super) pieces: [(usize, usize); 3],
    /// the page-aligned lead offsets, as `stage_record` keeps them
    pub(super) dest: Option<[usize; 3]>,
}

/// The experts copied for the next ring of `layer`, with the bank the copies read (held while they may run).
pub(super) struct PendingPrefetch<'ctx> {
    pub(super) layer: usize,
    pub(super) bank: Rc<crate::MappedExpertBank<'ctx>>,
    pub(super) blob: usize,
    pub(super) entries: Vec<PrefetchEntry>,
}

/// The policy (none: off), the per-layer miss history and the copied set waiting for its ring.
#[derive(Default)]
pub(super) struct RingPrefetch<'ctx> {
    pub(super) policy: Option<RingPrefetchPolicy>,
    pub(super) history: Option<MissHistory>,
    pub(super) pending: Option<PendingPrefetch<'ctx>>,
    /// the engine's driver error trace (`LELEKA_TRACE_DRIVER_ERRORS` / `LELEKA_BRINGUP_TRACE`): name every refused ring
    /// check and every prefetch decision on stderr
    pub(super) trace_errors: bool,
}

/// The bank spans and matrix formats of one predicted expert, as the caller resolved them; `None` skips it.
pub type PrefetchSource = Option<([ResidentExpertBankSpan; 3], [MmqFormat; 3])>;

/// The ring the prefetch fills: the row lease's read, the registered bank and the layer about to run.
pub struct PrefetchTarget<'a, 'arena, 'loan, 'ctx> {
    pub read: &'a crate::OriginalDeviceGrRead<'arena, 'loan, 'ctx>,
    pub bank: &'a Rc<crate::MappedExpertBank<'ctx>>,
    pub layer: usize,
}

impl<'ctx> OriginalMmqCopySchedule<'ctx> {
    /// Switches the prefetch on (with its policy) or off; the miss history starts empty.
    pub fn set_ring_prefetch(&mut self, policy: Option<RingPrefetchPolicy>) {
        self.prefetch.history = policy.map(|p| MissHistory::new(p.window));
        self.prefetch.policy = policy;
    }

    /// The engine's driver error trace: a refused copy-ring check prints a `RING-REFUSE` line naming it, and the
    /// prefetch prints its decisions (`RING-PREFETCH`). No environment is read here.
    pub fn set_ring_error_trace(&mut self, on: bool) {
        self.prefetch.trace_errors = on;
    }

    /// With the trace on: `RING-REFUSE layer check source stage_next reserved slots sources error`.
    pub(crate) fn trace_refusal(
        &self,
        layer: usize,
        check: &str,
        (index, state): (usize, (usize, usize, usize, usize)),
        error: &Error,
    ) {
        if self.prefetch.trace_errors {
            let (next, reserved, slots, sources) = state;
            let ring = format!("stage_next={next} reserved={reserved} slots={slots} sources={sources}");
            eprintln!("RING-REFUSE layer={layer} check={check} source={index} {ring} error={error:?}");
        }
    }

    /// With the trace on: one `RING-PREFETCH` line per decision.
    pub(super) fn trace_prefetch(&self, what: std::fmt::Arguments<'_>) {
        if self.prefetch.trace_errors {
            eprintln!("RING-PREFETCH {what}");
        }
    }

    pub fn ring_prefetch(&self) -> Option<RingPrefetchPolicy> {
        self.prefetch.policy
    }

    /// Copies the predicted missing experts of `target.layer` into its ring's stage slots; returns how many. Never
    /// fails the caller: a refused or failed prefetch copies less (or nothing) and the ring copies the rest as usual.
    pub fn prefetch_ring_layer(
        &mut self,
        target: PrefetchTarget<'_, '_, '_, 'ctx>,
        mut sources: impl FnMut(u32) -> PrefetchSource,
    ) -> usize {
        if self.prefetch.policy.is_none() || self.cancel_ring_prefetch().is_err() || !self.prefetch_allowed(&target) {
            return 0;
        }
        let _span = crate::host_profile::span("ring.prefetch_issue");
        let issued = self.issue_prefetch(&target, &mut sources);
        if let Err(error) = &issued {
            // a copy may have been queued for the failed expert: let it land before anything is dropped
            crate::host_profile::add("ring.prefetch_failed", 1.0);
            self.trace_prefetch(format_args!("layer={} issue failed: {error:?}", target.layer));
            let _ = self.copy.as_ref().map(OriginalGpuStream::synchronize);
        }
        let count = self.prefetch.pending.as_ref().map_or(0, |p| p.entries.len());
        self.trace_prefetch(format_args!("layer={} issued={count}", target.layer));
        if count == 0 {
            self.prefetch.pending = None;
        } else {
            self.detach_drains();
        }
        count
    }

    /// `detach_drains` only (EXPERIMENTAL): the mixer's drains stop waiting for the prefetch copies; the next ring's
    /// `take_ring_prefetch` restores them.
    fn detach_drains(&mut self) {
        if !self.prefetch.policy.is_some_and(|p| p.detach_drains) {
            return;
        }
        if let Some(Ok(copy)) = self.copy.as_mut().map(|c| c.with_enqueue(Ok)) {
            crate::compute_drain::set_background(copy);
        }
    }

    /// No chunk stream, a registered (page-locked) bank, a healthy schedule and a layer that exists.
    fn prefetch_allowed(&self, target: &PrefetchTarget<'_, '_, '_, 'ctx>) -> bool {
        self.stream.is_none()
            && !self.is_failed()
            && target.layer < 48
            && !target.bank.pageable()
            && target.bank.cache_context_matches(self.context)
            && target.read.context_matches(self.context)
            && !skip_expert_dma()
            && crate::compute_drain::background() == 0
    }

    /// Predicts, then copies expert after expert into slots 0, 1, ...; the set is kept as it grows.
    fn issue_prefetch(
        &mut self,
        target: &PrefetchTarget<'_, '_, '_, 'ctx>,
        sources: &mut impl FnMut(u32) -> PrefetchSource,
    ) -> Result<()> {
        let lease = target.read.lease();
        let slots = lease.copy_ring_slots()?.min(self.events.len());
        let policy = self.prefetch.policy.ok_or(Error::ContextPoisoned)?;
        let history = self.prefetch.history.as_ref().ok_or(Error::ContextPoisoned)?;
        let resident = |e: u32| lease.cache_expert_span(target.layer, e as usize).map_or(true, |s| s.is_some());
        let experts = history.predict(target.layer, policy.budget(slots), resident);
        for expert in experts {
            let Some((spans, formats)) = sources(expert) else { continue };
            self.prefetch_one(target, &spans, formats)?;
        }
        Ok(())
    }

    /// Copies one expert into the next free prefetch slot; an expert of another format than the set is skipped.
    fn prefetch_one(
        &mut self,
        target: &PrefetchTarget<'_, '_, '_, 'ctx>,
        spans: &[ResidentExpertBankSpan; 3],
        formats: [MmqFormat; 3],
    ) -> Result<()> {
        let plan = Self::prefetch_plan(target.layer, formats)?;
        let pending = self.prefetch.pending.get_or_insert_with(|| PendingPrefetch {
            layer: target.layer,
            bank: Rc::clone(target.bank),
            blob: plan.blob,
            entries: Vec::new(),
        });
        if pending.blob != plan.blob {
            return Ok(());
        }
        let slot = pending.entries.len();
        let span = target.read.lease().copy_ring_span(slot)?;
        Self::check_prefetch_slot(target.read, span, plan.blob)?;
        let entry = Ring::prefetch_into_slot(self, target.bank, spans, (slot, span), &plan)?;
        self.prefetch.pending.as_mut().ok_or(Error::ContextPoisoned)?.entries.push(entry);
        profile_prefetch("ring.prefetch_issued", 1, plan.blob);
        Ok(())
    }

    /// The ring plan of one expert of `layer` in `formats` (the same checks as `Ring::new`).
    fn prefetch_plan(layer: usize, formats: [MmqFormat; 3]) -> Result<RingPlan> {
        if formats[0] != formats[1] || !FORMATS[..5].contains(&formats[0]) || !FORMATS[5..].contains(&formats[2]) {
            return Err(Error::InvalidProjectionShape);
        }
        let (gu, down, blob) = Ring::blob_geometry(&formats)?;
        Ok(RingPlan { layer, groups: 0, formats, gu, down, blob, count: 0 })
    }

    /// A stage slot holds the blob and overlaps no temporary role of the arena (`Ring::admit_slots`).
    fn check_prefetch_slot(
        read: &crate::OriginalDeviceGrRead<'_, '_, 'ctx>,
        (h, n): (ffi::BufferHandle, usize),
        blob: usize,
    ) -> Result<()> {
        if n < blob {
            return Err(Error::InvalidSize);
        }
        h.validate_projection_extent(n, 256)?;
        for role in 0..TMP {
            let (a, m) = GroupArena::span(read, role)?;
            if h.overlaps(blob, a, m) {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok(())
    }

    /// The copied set for the ring being built (the drains wait for the copy stream again from here on).
    pub(super) fn take_ring_prefetch(&mut self) -> Option<PendingPrefetch<'ctx>> {
        let pending = self.prefetch.pending.take()?;
        self.restore_drains();
        Some(pending)
    }

    /// Drops a set no ring consumes: its copies finish before the bank reference goes.
    pub(super) fn drain_dropped_prefetch(&mut self, pending: PendingPrefetch<'ctx>) -> Result<()> {
        let drained = self.copy.as_ref().map_or(Ok(()), OriginalGpuStream::synchronize);
        if drained.is_err() {
            self.failed = true;
            std::mem::forget(pending);
            return drained;
        }
        drop(pending);
        Ok(())
    }

    /// Drops a set no ring took (a failed chunk, a chunk stream starting, the forward's exit). Idempotent.
    pub fn cancel_ring_prefetch(&mut self) -> Result<()> {
        let Some(pending) = self.take_ring_prefetch() else { return Ok(()) };
        self.trace_prefetch(format_args!("layer={} cancelled={}", pending.layer, pending.entries.len()));
        profile_prefetch("ring.prefetch_wasted", pending.entries.len(), pending.blob);
        self.drain_dropped_prefetch(pending)
    }

    /// Drains wait for the copy stream again; buffers freed meanwhile are released now.
    fn restore_drains(&mut self) {
        if crate::compute_drain::background() != 0 && self.stream.is_none() {
            crate::compute_drain::set_background(0);
            if self.context.flush_deferred_frees().is_err() {
                self.failed = true;
            }
        }
    }
}
