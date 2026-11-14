//! Literal native decode attention over the real resident mapped journal.
//! No page restore, no host snapshot/image. Full scans and actual clock remain.
use super::{DeviceBuffer, Error, NativeBatchWorkspace, QsaAttentionInputs, QsaNativeDecode, Result};
use crate::qsa_prompt_kv::{OriginalQsaMappedJournal, OriginalQsaMappedPrefix};
pub struct OriginalQsaResidentDecodeCompletion<'loan, 'ctx> {
    owner: &'loan mut QsaNativeDecode<'ctx>,
    _kv: &'loan mut OriginalQsaMappedJournal<'ctx>,
    _snapshot: &'loan OriginalQsaMappedPrefix,
    t: usize,
}
impl<'ctx> QsaNativeDecode<'ctx> {
    pub fn attend_resident<'loan>(
        &'loan mut self,
        w: &mut NativeBatchWorkspace<'ctx>,
        kv: &'loan mut OriginalQsaMappedJournal<'ctx>,
        snapshot: &'loan OriginalQsaMappedPrefix,
        inputs: &QsaAttentionInputs<'_, '_>,
    ) -> Result<OriginalQsaResidentDecodeCompletion<'loan, 'ctx>> {
        let t = inputs.t;
        self.validate()?;
        w.validate_context(self.context)?;
        kv.validate_context(self.context)?;
        kv.validate_prefix(snapshot)?;
        let handles = self.admit_inputs(w, inputs, |b| kv.reject_alias(b))?;
        let (status, out) = self.guard_pass(w, handles, (t, snapshot.next_position()))?;
        let (pools, table, _) = kv.resolved_addresses(w, snapshot, inputs)?;
        self.attention_passes(w, (pools, table), handles, (status, out, t))?;
        Ok(OriginalQsaResidentDecodeCompletion { owner: self, _kv: kv, _snapshot: snapshot, t })
    }
}
impl OriginalQsaResidentDecodeCompletion<'_, '_> {
    pub fn rows(&self) -> usize {
        self.t
    }
    pub fn with_output<R>(&self, f: impl FnOnce(&DeviceBuffer<'_>, usize) -> Result<R>) -> Result<R> {
        self.owner.validate()?;
        f(self.owner.output.as_ref().ok_or(Error::ContextPoisoned)?, self.t)
    }
    pub fn into_values(self) -> Result<Box<[f32]>> {
        self.owner.validate()?;
        let mut all = Vec::new();
        all.try_reserve_exact(self.t * 6144 * 4).map_err(|_| Error::HostAllocation)?;
        all.resize(self.t * 6144 * 4, 0);
        crate::qsa_prompt_kv::read_range(self.owner.output.as_ref().ok_or(Error::ContextPoisoned)?, 0, &mut all)?;
        let mut values = Vec::new();
        values.try_reserve_exact(self.t * 6144).map_err(|_| Error::HostAllocation)?;
        for b in all[..self.t * 6144 * 4].chunks_exact(4) {
            values.push(f32::from_le_bytes(b.try_into().map_err(|_| Error::InvalidSize)?));
        }
        Ok(values.into_boxed_slice())
    }
}
