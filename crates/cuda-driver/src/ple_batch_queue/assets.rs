//! Sealed PTX assets and row read-back of the PLE batch queue: verifies pinned PTX digest and length, and reads
//! one completed row (streams and history) to the host, poisoning the context if the drain is uncertain.
//! Also holds the Context constructors of the queue and the completion that reports numerical refusals.

use super::{
    BufferHandle, Context, Error, PACK_PTX, PACK_PTX_BYTES, PACK_PTX_SHA256, PTX, PTX_BYTES, PTX_SHA256,
    PleBatchCompletion, PleBatchQueue, PleBatchRow, PleBf16Mode, PleClosedRefusal, REFUSALS, Result, combine, decode,
    float_owner, staging,
};

pub(super) fn assets() -> Result<[&'static [u8]; 2]> {
    check_ptx(PTX_SHA256, PTX_BYTES, PTX)?;
    check_ptx(PACK_PTX_SHA256, PACK_PTX_BYTES, PACK_PTX)?;
    Ok([PACK_PTX, PTX])
}
/// A sealed PTX is a pinned, NUL-terminated, NUL-free ASCII text of exactly the pinned length and digest.
fn check_ptx(sha: Option<[u8; 32]>, length: Option<usize>, ptx: &[u8]) -> Result<()> {
    let expected = sha.ok_or(Error::UnsupportedQwenOperation)?;
    let bytes = length.ok_or(Error::UnsupportedQwenOperation)?;
    if bytes.checked_add(1) != Some(ptx.len())
        || ptx.last() != Some(&0)
        || ptx[..bytes].contains(&0)
        || !ptx[..bytes].is_ascii()
        || crate::qwen_ffi::sha256(&ptx[..bytes]) != expected
    {
        return Err(Error::UnsupportedQwenOperation);
    }
    Ok(())
}
impl PleBatchCompletion<'_, '_> {
    pub fn rows(&self) -> usize {
        self.rows
    }
    /// Earliest chronological row, then the original ten-stage guard order.
    pub fn numerical_refusal(&self) -> Option<(usize, PleClosedRefusal)> {
        self.flags.iter().enumerate().find_map(|(i, flag)| (*flag != 0).then_some((i / 10, REFUSALS[i % 10])))
    }
    /// Single-use chronological consumption, from the actual completed whole
    /// result and history snapshot owners. None means the recorded numerical
    /// refusal; no numerical error is reclassified as CUDA transport failure.
    pub fn take_row(&mut self, index: usize) -> Result<Option<PleBatchRow>> {
        if index != self.next || index >= self.rows {
            return Err(Error::InvalidQwenShape);
        }
        if self.numerical_refusal().is_some() {
            return Ok(None);
        }
        let handles = self.owner.handles()?;
        let streams = handles[1].checked_subspan(self.owner.sizes[1], index * 40960, 40960)?;
        let history = handles[11].checked_subspan(self.owner.sizes[11], index * 368640, 368640)?;
        let (sv, hv) = self.owner.read_row(streams, history)?;
        self.next += 1;
        Ok(Some(PleBatchRow { streams: sv.into_boxed_slice(), history: hv.into_boxed_slice() }))
    }
}
impl PleBatchQueue<'_> {
    /// Downloads one row's streams and history; an uncertain drain leaks the staging buffers.
    fn read_row(&mut self, streams: BufferHandle, history: BufferHandle) -> Result<(Vec<f32>, Vec<f32>)> {
        let mut sb = staging(40960)?;
        let mut hb = staging(368640)?;
        let mut sv = float_owner(10240)?;
        let mut hv = float_owner(92160)?;
        let context = self.context;
        let guard = context.enter()?;
        let operation =
            context.driver.api.copy_to(streams, &mut sb).and_then(|()| context.driver.api.copy_to(history, &mut hb));
        let sync = context.driver.api.synchronize();
        let pop = guard.finish();
        self.settle_row([operation, sync, pop], (sb, hb, sv, hv)).map(|(sb, hb, mut sv, mut hv)| {
            decode(&sb, &mut sv);
            decode(&hb, &mut hv);
            (sv, hv)
        })
    }
    /// Marks the queue failed on any error; an uncertain drain leaks the host buffers.
    #[allow(clippy::type_complexity)]
    fn settle_row(
        &mut self,
        [operation, sync, pop]: [Result<()>; 3],
        bufs: (Vec<u8>, Vec<u8>, Vec<f32>, Vec<f32>),
    ) -> Result<(Vec<u8>, Vec<u8>, Vec<f32>, Vec<f32>)> {
        if operation.is_err() || sync.is_err() || pop.is_err() {
            self.failed = true;
            self.context.poisoned.set(true);
        }
        if sync.is_err() || pop.is_err() {
            std::mem::forget(bufs);
            self.context.retain_driver();
            // Those genuine owners were retained, so no later statement may
            // borrow them even if a compiler cannot infer the failed drain.
            return combine(combine(operation, sync), pop).and_then(|()| Err(Error::ContextPoisoned));
        }
        combine(combine(operation, sync), pop)?;
        Ok(bufs)
    }
}
impl Context<'_> {
    pub fn ple_batch_queue(&self, mode: PleBf16Mode) -> Result<PleBatchQueue<'_>> {
        PleBatchQueue::new(self, mode)
    }
    pub fn ple_batch_queue_for_prompt(&self, mode: PleBf16Mode, capacity: usize) -> Result<PleBatchQueue<'_>> {
        PleBatchQueue::new_capacity(self, mode, capacity)
    }
}
