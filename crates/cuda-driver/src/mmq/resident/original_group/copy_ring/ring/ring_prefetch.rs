//! The copy ring's side of the EXPERIMENTAL prefetch (`LELEKA_PREFILL_RING_PREFETCH`,
//! docs/experiments/ring-prefetch.md): one prefetch copy into a stage slot, the miss history a ring feeds, and the
//! adoption of the prefetched set when the router result is known. A prefetched expert is read by the same gather from
//! the same bytes; only the time of its copy changes.

use super::super::ring_prefetch_issue::{PendingPrefetch, PrefetchEntry};
use super::{Error, OriginalMmqCopySchedule, Rc, ResidentExpertBankSpan, Result, Ring, RingPlan, Slot, ffi};
use crate::ring_prefetch::{self, ExpertMask, RingRefusal, SlotState, mask_set, match_prefetch};

/// `(address, length)` of the gate, up and down host ranges: the identity of the bytes a copy moved.
pub(in super::super) type Pieces = [(usize, usize); 3];

impl<'read, 'ctx> Ring<'read, 'ctx> {
    /// The host ranges of an expert as addresses, compared between the prefetch and the routed source.
    pub(in super::super) fn piece_ids(
        bank: &crate::MappedExpertBank<'ctx>,
        spans: &[ResidentExpertBankSpan; 3],
    ) -> Result<Pieces> {
        Ok(Self::source_pieces(bank, spans)?.map(|p| (p.as_ptr() as usize, p.len())))
    }

    /// Copies one expert into stage slot `slot` (span `span`) on the schedule's copy stream exactly as `stage_one` does
    /// and records the slot's `copied` event. The spans are checked like a routed source's first.
    pub(in super::super) fn prefetch_into_slot(
        schedule: &mut OriginalMmqCopySchedule<'ctx>,
        bank: &crate::MappedExpertBank<'ctx>,
        spans: &[ResidentExpertBankSpan; 3],
        (slot, span): (usize, (ffi::BufferHandle, usize)),
        plan: &RingPlan,
    ) -> Result<PrefetchEntry> {
        Self::check_source_spans(bank, spans, true, plan)?;
        let target = Slot { span: span.0, bytes: span.1, state: Default::default() };
        if target.bytes < plan.blob {
            return Err(Error::InvalidSize);
        }
        let dest = Self::prefetch_copy(schedule, bank, spans, &target, plan)?;
        let copy = schedule.copy.as_mut().ok_or(Error::ContextPoisoned)?;
        let events = schedule.events.get_mut(slot).ok_or(Error::InvalidProjectionShape)?;
        events.copied.as_mut().ok_or(Error::ContextPoisoned)?.record(copy)?;
        let expert = spans[0].expert();
        Ok(PrefetchEntry { expert, slot, span, pieces: Self::piece_ids(bank, spans)?, dest })
    }

    /// The page-aligned supersets side by side when they fit, else the exact pieces (`stage_copy_pieces`).
    fn prefetch_copy(
        schedule: &mut OriginalMmqCopySchedule<'ctx>,
        bank: &crate::MappedExpertBank<'ctx>,
        spans: &[ResidentExpertBankSpan; 3],
        slot: &Slot,
        plan: &RingPlan,
    ) -> Result<Option<[usize; 3]>> {
        let api = schedule.api.as_ref().ok_or(Error::ContextPoisoned)?;
        let copy = schedule.copy.as_mut().ok_or(Error::ContextPoisoned)?;
        if let Some(parts) = Self::aligned_parts(bank, spans, slot.bytes)? {
            Self::copy_aligned(copy, api, slot, &parts)?;
            return Ok(Some([parts[0].2 + parts[0].1, parts[1].2 + parts[1].1, parts[2].2 + parts[2].1]));
        }
        let operands = Self::exact_operands(bank, slot, spans, (plan.gu, plan.down))?;
        Self::copy_exact(copy, api, bank, operands)?;
        Ok(None)
    }

    /// With the prefetch on, this layer's missed set (routed and not resident) joins the layer's history.
    pub(super) fn record_ring_misses(&mut self, plan: &RingPlan) {
        let Some(history) = self.schedule.prefetch.history.as_mut() else { return };
        let mut missed: ExpertMask = [0; 8];
        for source in self.sources.iter().filter(|s| s.resident.is_none()) {
            mask_set(&mut missed, source.spans[0].expert() as usize);
        }
        history.record(plan.layer, missed);
    }

    /// Takes the schedule's prefetched set: a routed, non-resident source whose bytes a prefetch copied is read from
    /// that slot (reserved until its gather); every other prefetched slot stays free. A set issued for another layer,
    /// bank or arena is dropped once its copies are drained.
    pub(super) fn adopt_prefetch(&mut self, plan: &RingPlan) -> Result<()> {
        let Some(pending) = self.schedule.take_ring_prefetch() else { return Ok(()) };
        // the ring's drain also covers the prefetch copies, whatever happens below
        self.submitted = true;
        self.drained = false;
        if !self.prefetch_usable(&pending, plan) {
            let (layer, n) = (pending.layer, pending.entries.len());
            self.schedule.trace_prefetch(format_args!("layer={} dropped={n} issued_for={layer}", plan.layer));
            profile_prefetch("ring.prefetch_wasted", pending.entries.len(), plan.blob);
            return self.schedule.drain_dropped_prefetch(pending);
        }
        let experts: Vec<u32> = pending.entries.iter().map(|e| e.expert).collect();
        let needs: Vec<Option<u32>> = self
            .sources
            .iter()
            .map(|s| (s.resident.is_none() && s.job.is_none()).then(|| s.spans[0].expert()))
            .collect();
        let matched = match_prefetch(&experts, &needs);
        let mut hits = 0;
        for (source, entry) in matched.hits {
            hits += usize::from(self.consume_prefetched(source, &pending.entries[entry])?);
        }
        let wasted = pending.entries.len() - hits;
        self.schedule.trace_prefetch(format_args!("layer={} hits={hits} wasted={wasted}", plan.layer));
        profile_prefetch("ring.prefetch_hit", hits, plan.blob);
        profile_prefetch("ring.prefetch_wasted", wasted, plan.blob);
        Ok(())
    }

    /// Whether the set was issued for this layer, from this ring's bank, into this arena's slots, with no chunk stream.
    fn prefetch_usable(&self, pending: &PendingPrefetch<'ctx>, plan: &RingPlan) -> bool {
        let same_bank = self.bank.as_ref().is_some_and(|b| Rc::ptr_eq(b, &pending.bank));
        let same_slots = pending.entries.iter().all(|e| {
            self.slots.get(e.slot).is_some_and(|s| (s.span, s.bytes) == e.span && s.state == SlotState::default())
        });
        pending.layer == plan.layer
            && pending.blob == plan.blob
            && same_bank
            && same_slots
            && self.schedule.stream.is_none()
    }

    /// Source `source` reads the prefetched slot when the copied bytes are its own; returns whether it does.
    fn consume_prefetched(&mut self, source: usize, entry: &PrefetchEntry) -> Result<bool> {
        let bank = self.bank.as_ref().ok_or(Error::ContextPoisoned)?;
        if Self::piece_ids(bank, self.sources[source].spans)? != entry.pieces {
            return Ok(false);
        }
        let slot = &mut self.slots[entry.slot];
        slot.state = SlotState::PREFETCHED;
        self.reserved += 1;
        let source = &mut self.sources[source];
        (source.slot, source.dest, source.prefetched) = (Some(entry.slot), entry.dest, true);
        Ok(true)
    }

    /// Whether `stage_one` copies source `index` (`Ok(false)`: resident, a chunk-stream entry or prefetched).
    pub(super) fn stage_needed(&self, index: usize) -> std::result::Result<bool, RingRefusal> {
        let source = &self.sources[index];
        let no_copy = source.resident.is_some() || source.entry.is_some();
        ring_prefetch::stage_needed(no_copy, source.prefetched, source.slot.is_some())
    }

    /// The slot `stage_one` copies into: the next one in ring order no prefetched source holds (`stage_next` itself
    /// without a prefetch), refused when it still holds an unread copy.
    pub(super) fn stage_target(&self) -> std::result::Result<usize, RingRefusal> {
        ring_prefetch::stage_target(self.slots.len(), self.stage_next, |s| self.slots[s].state)
    }

    /// Whether source `index` can be staged now: it needs no copy, or some unreserved slot is free. Always true for the
    /// literal ring (no prefetch adopted); after a prefetch, a copy waits for a gather when every unreserved slot still
    /// holds an unread copy (also once every hit was gathered: the slot order no longer follows the gather order).
    pub(in super::super::super) fn stage_room(&self, index: usize) -> bool {
        if index >= self.sources.len() {
            return true;
        }
        !matches!(self.stage_needed(index), Ok(true)) || self.stage_target().is_ok()
    }

    /// The error of a refused ring check (`InvalidProjectionShape`); with the driver error trace on, a `RING-REFUSE`
    /// line names the check, the layer, the source and the slot bookkeeping.
    pub(in super::super::super) fn refuse(&self, refusal: RingRefusal, index: usize) -> Error {
        self.traced(refusal.check(), index, Error::InvalidProjectionShape)
    }

    /// `error`, traced under the check name `check` when the driver error trace is on.
    pub(in super::super::super) fn traced(&self, check: &'static str, index: usize, error: Error) -> Error {
        let state = (self.stage_next, self.reserved, self.slots.len(), self.sources.len());
        self.schedule.trace_refusal(usize::from(self.layer), check, (index, state), &error);
        error
    }
}
/// `LELEKA_SERVE_PROFILE`: one call of `name` per expert, its MB as the value.
pub(in super::super) fn profile_prefetch(name: &'static str, experts: usize, blob: usize) {
    for _ in 0..experts {
        crate::host_profile::add(name, blob as f64 / 1e6);
    }
}
