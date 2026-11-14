//! Issuer side of stream-all: options read from STRATA_PREFILL_* settings (minimum rows, issuer thread on/off),
//! event bank retirement, and the issuer thread that issues every copy job in ascending order.

use super::{
    Arc, Error, EventBank, Issuer, Ordering, OriginalGpuStream, OriginalPromptRows, OriginalStreamAllCompleted,
    OriginalStreamAllOptions, Result, Shared, abi, combine, thread,
};

impl OriginalStreamAllOptions {
    pub fn from_environment() -> Self {
        fn atoi(s: &str) -> i64 {
            let mut bytes = s.trim_start().bytes().peekable();
            let negative = bytes.peek() == Some(&b'-');
            if bytes.peek().is_some_and(|c| *c == b'-' || *c == b'+') {
                bytes.next();
            }
            let mut n = 0i64;
            while let Some(c @ b'0'..=b'9') = bytes.next() {
                n = n.saturating_mul(10).saturating_add(i64::from(c - b'0'));
            }
            if negative { n.saturating_neg() } else { n }
        }
        Self {
            minimum_rows: crate::settings::var("STRATA_PREFILL_STREAM_MIN")
                .ok()
                .as_deref()
                .map_or(1024, |s| atoi(s).max(0) as usize),
            issuer: crate::settings::var("STRATA_PREFILL_ISSUER").ok().as_deref().is_none_or(|s| atoi(s) != 0),
        }
    }
    pub fn eligible(self, actual_rows: usize, actual_ring: usize) -> bool {
        actual_ring > 8 && actual_rows >= self.minimum_rows
    }
}
impl EventBank {
    pub(in super::super::super) fn retire(&self, api: &abi::Api) -> Result<()> {
        let mut result = Ok(());
        for (i, live) in self.live.iter().enumerate() {
            if live.load(Ordering::Acquire) {
                result = combine(result, api.event_sync(self.copied[i]));
                result = combine(result, api.event_sync(self.used[i]));
            }
        }
        if result.is_ok() {
            for e in self.copied.iter().chain(&self.used) {
                result = combine(result, api.event_destroy(*e));
            }
        }
        result
    }
}
impl Issuer {
    pub(in super::super) fn fail(&self, error: Error) {
        self.failed.store(true, Ordering::Release);
        self.stop.store(true, Ordering::Release);
        if let Ok(mut first) = self.error.lock() {
            if first.is_none() {
                *first = Some(error);
            }
        }
    }
    pub(in super::super) fn error(&self) -> Error {
        self.error.lock().ok().and_then(|mut e| e.take()).unwrap_or(Error::ContextPoisoned)
    }
    pub(in super::super) fn issue_one(&self, api: &abi::Api, stager: &Shared, copy: usize, k: usize) -> Result<()> {
        self.check_not_failed(stager)?;
        let entry = self.entries.get(k).ok_or(Error::InvalidSize)?;
        let sl = k % self.ring;
        // stage_live is equivalent to k>=ring for this fresh chronological sequence.
        if self.events.live[sl].load(Ordering::Acquire) {
            api.wait(copy, self.events.used[sl])?;
        }
        if !self.await_staged(stager, entry.job)? {
            return Ok(());
        }
        let hs = stager.slots[entry.job % stager.slots.len()];
        api.copy_slot(self.targets[sl], hs, entry.bytes, copy)?; // exactly ONE contiguous GUD H2D
        api.record(hs.event, copy)?;
        stager.issued.store(entry.job + 1, Ordering::Release);
        api.record(self.events.copied[sl], copy)?;
        self.events.live[sl].store(true, Ordering::Release);
        self.issued.store(k + 1, Ordering::Release);
        Ok(())
    }
    fn check_not_failed(&self, stager: &Shared) -> Result<()> {
        if self.failed.load(Ordering::Acquire) || stager.failed.load(Ordering::Acquire) {
            return Err(Error::ContextPoisoned);
        }
        Ok(())
    }
    /// Spins until the stager has staged `job`; `false` when the issuer was told to stop first.
    fn await_staged(&self, stager: &Shared, job: usize) -> Result<bool> {
        while stager.ready[job].load(Ordering::Acquire) == 0 {
            if self.stop.load(Ordering::Acquire) {
                return Ok(false);
            }
            if stager.failed.load(Ordering::Acquire) {
                return Err(Error::ContextPoisoned);
            }
            thread::yield_now();
        }
        Ok(true)
    }
}
pub(in super::super) fn issuer_thread(
    api: Arc<abi::Api>,
    shared: Arc<Issuer>,
    stager: Arc<Shared>,
    context: usize,
    copy: usize,
) {
    let entered = api.worker_enter(context);
    if let Err(e) = entered {
        shared.fail(e);
        return;
    }
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| issue_all(&api, &shared, &stager, copy)));
    match result {
        Ok(Ok(())) => {}
        Ok(Err(e)) => shared.fail(e),
        Err(_) => shared.fail(Error::InvalidDriverValue("Original issuer panic")),
    }
    if let Err(e) = api.worker_leave(context) {
        shared.fail(e);
    }
}
/// Issues every entry in chronological order, never more than a ring ahead of the consumer; a stop request ends it
/// quietly.
fn issue_all(api: &abi::Api, shared: &Issuer, stager: &Shared, copy: usize) -> Result<()> {
    for k in 0..shared.entries.len() {
        while k >= shared.consumed.load(Ordering::Acquire).saturating_add(shared.ring) {
            if shared.stop.load(Ordering::Acquire) {
                return Ok(());
            }
            thread::yield_now();
        }
        if shared.stop.load(Ordering::Acquire) {
            return Ok(());
        }
        shared.issue_one(api, stager, copy, k)?;
    }
    Ok(())
}
impl<'arena, 'loan, 'ctx> OriginalStreamAllCompleted<'arena, 'loan, 'ctx> {
    pub fn streamed_experts(&self) -> usize {
        self.streamed
    }
    pub fn into_parts(
        self,
    ) -> (OriginalPromptRows<'arena, 'loan, 'ctx>, OriginalGpuStream<'ctx>, OriginalGpuStream<'ctx>) {
        (self.rows, self.copy, self.compute)
    }
}
