//! The lent-slot refill with batched copies (`LELEKA_REFILL_BATCH`, EXPERIMENTAL, off by default): the same pieces as
//! `fill_slot_queued_on`, slot by slot and role by role, handed to `cuMemcpyBatchAsync_v2` in calls of a few hundred
//! copies inside one context entry. The bytes, destinations and source order are those of the per-copy path.
use super::{
    Error, MappedExpertBank, OriginalExpertCache, Rc, ResidentExpertBankSpan, Result, RetainedFill, State, api, combine,
};
use crate::RefillBatchReport;
use crate::refill_batch_copy::{HostCopy, issue_copies, per_copy};

/// How one batched refill is issued.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RefillBatchOptions {
    /// The copies belong on the cache's own non-blocking fill stream (`fill_slot_queued_async`); otherwise they are
    /// ordered after the legacy default stream's earlier work (`fill_slot_queued`).
    pub own_stream: bool,
    /// Copies per `cuMemcpyBatchAsync_v2` call (1 to 4096).
    pub max_copies_per_call: usize,
}

impl<'ctx> OriginalExpertCache<'ctx> {
    /// `fill_slot_queued`/`_async` of every `(slot, spans)` in order, with the copies batched. All slots are checked
    /// and their sources retained before anything is queued; a check failure queues nothing. A driver failure poisons
    /// the cache as the per-copy path does; a refused batch call is reported once and the rest goes per copy.
    /// `sync_queued` is the fence, as for the per-copy fills.
    pub fn fill_slots_queued_batched(
        &mut self,
        bank: &Rc<MappedExpertBank<'ctx>>,
        fills: Vec<(usize, [ResidentExpertBankSpan; 3])>,
        options: RefillBatchOptions,
    ) -> Result<RefillBatchReport> {
        if fills.is_empty() {
            return self.ensure_live().map(|()| RefillBatchReport::default());
        }
        let copies = self.refill_copies(bank, &fills)?;
        let next_fills = self.fills.checked_add(fills.len() as u64).ok_or(Error::InvalidSize)?;
        let slots = self.retain_refill(bank, fills)?;
        let guard = self.context.enter()?;
        let issued = self.issue_refill(&copies, options, !bank.pageable());
        let mut report = match combine(issued, guard.finish()) {
            Ok(report) => report,
            Err(error) => {
                self.poison();
                return Err(error);
            }
        };
        for &slot in &slots {
            self.states[slot] = State::Queued;
        }
        self.fills = next_fills;
        report.slots = slots.len();
        count_refill(&report);
        Ok(report)
    }
    /// Every piece of every slot, in the per-copy path's order; checks each slot like `fill_slot_queued_on`.
    fn refill_copies<'b>(
        &self,
        bank: &'b MappedExpertBank<'ctx>,
        fills: &[(usize, [ResidentExpertBankSpan; 3])],
    ) -> Result<Vec<HostCopy<'b>>> {
        let mut seen = vec![false; self.states.len()];
        let mut copies = Vec::new();
        copies.try_reserve(fills.len() * 3).map_err(|_| Error::HostAllocation)?;
        for (slot, spans) in fills {
            if std::mem::replace(seen.get_mut(*slot).ok_or(Error::InvalidSize)?, true) {
                return Err(Error::InvalidSize);
            }
            self.slot_copies(bank, (*slot, spans), &mut copies)?;
        }
        Ok(copies)
    }
    fn slot_copies<'b>(
        &self,
        bank: &'b MappedExpertBank<'ctx>,
        (slot, spans): (usize, &[ResidentExpertBankSpan; 3]),
        copies: &mut Vec<HostCopy<'b>>,
    ) -> Result<()> {
        let (handle, capacity) = self.check_fill(slot, bank, spans)?;
        let mut offset = 0usize;
        for span in spans {
            let source = bank.cache_source(span)?;
            for (at, bytes) in bank.copy_pieces(source) {
                let destination = handle.checked_subspan(capacity, offset + at, bytes)?.qwen_address();
                copies.push(HostCopy { destination, source: &source[at..at + bytes] });
            }
            offset += source.len();
        }
        Ok(())
    }
    /// The real registered sources retained BEFORE any enqueue; returns the slots in order.
    fn retain_refill(
        &mut self,
        bank: &Rc<MappedExpertBank<'ctx>>,
        fills: Vec<(usize, [ResidentExpertBankSpan; 3])>,
    ) -> Result<Vec<usize>> {
        self.pending.try_reserve(fills.len()).map_err(|_| Error::HostAllocation)?;
        let mut slots = Vec::new();
        slots.try_reserve_exact(fills.len()).map_err(|_| Error::HostAllocation)?;
        for (slot, spans) in fills {
            self.pending.push(RetainedFill::Mapped { bank: Rc::clone(bank), spans: Box::new(spans) });
            slots.push(slot);
        }
        Ok(slots)
    }
    /// Inside the entered context: batched on the fill stream, or per copy on the per-copy path's stream when the
    /// driver has no batch entry, refused one before, or the bank is pageable (the batch is used for registered
    /// sources only).
    fn issue_refill(
        &mut self,
        copies: &[HostCopy<'_>],
        options: RefillBatchOptions,
        registered: bool,
    ) -> Result<RefillBatchReport> {
        self.attempted = true;
        let api = self.api.as_ref().ok_or(Error::ContextPoisoned)?;
        if self.batch_refused || !registered || !api.can_batch() {
            let stream = Self::fill_stream_for(Some(api), &mut self.fill_stream, options.own_stream)?;
            per_copy(api, copies, stream)?;
            return Ok(RefillBatchReport {
                copies: copies.len(),
                per_copy: copies.len(),
                ..RefillBatchReport::default()
            });
        }
        let stream = Self::batch_stream(api, (&mut self.fill_stream, &mut self.fill_event), options.own_stream)?;
        let (report, refused) = issue_copies(api, copies, stream, options.max_copies_per_call)?;
        if let Some(error) = refused {
            self.batch_refused = true;
            eprintln!(
                "leleka-serve: WARNING: the driver refused a batched expert refill ({error:?}); the rest of it and \
                 every later refill of this cache are issued one copy at a time (LELEKA_REFILL_BATCH)"
            );
        }
        Ok(report)
    }
    /// The fill stream; for a default-stream refill it first waits for an event recorded on the legacy default
    /// stream, so the batch runs after everything queued there before it (`cuMemcpyBatchAsync_v2` does not take the
    /// legacy default stream itself).
    fn batch_stream(
        api: &api::AsyncApi,
        (stream, event): (&mut Option<api::Stream>, &mut Option<api::Event>),
        own_stream: bool,
    ) -> Result<api::Stream> {
        let fill = Self::fill_stream_for(Some(api), stream, true)?;
        if !own_stream {
            if event.is_none() {
                *event = Some(api.create_event()?);
            }
            let after = event.ok_or(Error::ContextPoisoned)?;
            api.record(after, api::Stream(0))?;
            api.wait_event(fill, after)?;
        }
        Ok(fill)
    }
}

/// The refill's profile counters (`LELEKA_SERVE_PROFILE`): batch calls, copies they carried, copies issued singly.
fn count_refill(report: &RefillBatchReport) {
    crate::host_profile::add("refill.batch_calls", report.batch_calls as f64);
    crate::host_profile::add("refill.batch_copies", (report.copies - report.per_copy) as f64);
    crate::host_profile::add("refill.per_copy", report.per_copy as f64);
}
