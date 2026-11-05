//! Moved out of the parent module by STRA-338: fn assets, impl PleBatchCompletion, impl Context.

#[allow(unused_imports)]
use super::*;

pub(super) fn assets() -> Result<[&'static [u8]; 2]> {
    let expected = PTX_SHA256.ok_or(Error::UnsupportedQwenOperation)?;
    let bytes = PTX_BYTES.ok_or(Error::UnsupportedQwenOperation)?;
    if bytes.checked_add(1) != Some(PTX.len())
        || PTX.last() != Some(&0)
        || PTX[..bytes].contains(&0)
        || !PTX[..bytes].is_ascii()
        || crate::qwen_ffi::sha256(&PTX[..bytes]) != expected
    {
        return Err(Error::UnsupportedQwenOperation);
    }
    let expected = PACK_PTX_SHA256.ok_or(Error::UnsupportedQwenOperation)?;
    let bytes = PACK_PTX_BYTES.ok_or(Error::UnsupportedQwenOperation)?;
    if bytes.checked_add(1) != Some(PACK_PTX.len())
        || PACK_PTX.last() != Some(&0)
        || PACK_PTX[..bytes].contains(&0)
        || !PACK_PTX[..bytes].is_ascii()
        || crate::qwen_ffi::sha256(&PACK_PTX[..bytes]) != expected
    {
        return Err(Error::UnsupportedQwenOperation);
    }
    Ok([PACK_PTX, PTX])
}
impl PleBatchCompletion<'_, '_> {
    pub fn rows(&self) -> usize {
        self.rows
    }
    /// Earliest chronological row, then the original ten-stage guard order.
    pub fn numerical_refusal(&self) -> Option<(usize, PleClosedRefusal)> {
        self.flags
            .iter()
            .enumerate()
            .find_map(|(i, flag)| (*flag != 0).then_some((i / 10, REFUSALS[i % 10])))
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
        let mut sb = staging(40960)?;
        let mut hb = staging(368640)?;
        let mut sv = float_owner(10240)?;
        let mut hv = float_owner(92160)?;
        let context = self.owner.context;
        let guard = context.enter()?;
        let mut operation = context.driver.api.copy_to(streams, &mut sb);
        if operation.is_ok() {
            operation = context.driver.api.copy_to(history, &mut hb);
        }
        let sync = context.driver.api.synchronize();
        let pop = guard.finish();
        if operation.is_err() || sync.is_err() || pop.is_err() {
            self.owner.failed = true;
            context.poisoned.set(true);
        }
        if sync.is_err() || pop.is_err() {
            std::mem::forget((sb, hb, sv, hv));
            context.retain_driver();
            // Those genuine owners were retained, so no later statement may
            // borrow them even if a compiler cannot infer the failed drain.
            return combine(combine(operation, sync), pop)
                .and_then(|()| Err(Error::ContextPoisoned));
        }
        combine(combine(operation, sync), pop)?;
        decode(&sb, &mut sv);
        decode(&hb, &mut hv);
        self.next += 1;
        Ok(Some(PleBatchRow {
            streams: sv.into_boxed_slice(),
            history: hv.into_boxed_slice(),
        }))
    }
}
impl Context<'_> {
    pub fn ple_batch_queue(&self, mode: PleBf16Mode) -> Result<PleBatchQueue<'_>> {
        PleBatchQueue::new(self, mode)
    }
    pub fn ple_batch_queue_for_prompt(&self, mode:PleBf16Mode, capacity:usize)->Result<PleBatchQueue<'_>> {
        PleBatchQueue::new_capacity(self,mode,capacity)
    }
}
