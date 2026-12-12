//! Result side of QSA prompt attention: the completion view of the output bank (rows, borrowed output, host copy
//! of the values), the Drop of the owner and the launch grid of the guard kernels.

use super::{DeviceBuffer, Error, QsaPromptAttention, QsaPromptAttentionCompletion, Result};

impl Drop for QsaPromptAttention<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
impl QsaPromptAttentionCompletion<'_, '_> {
    pub fn rows(&self) -> usize {
        self.t
    }
    /// The bank is a real whole admitted-capacity allocation; active rows are separately checked.
    /// No fabricated DeviceBuffer or public raw subspan is returned.
    pub fn with_output<R>(&self, f: impl FnOnce(&DeviceBuffer<'_>, usize) -> Result<R>) -> Result<R> {
        self.owner.validate()?;
        f(self.owner.output.as_ref().ok_or(Error::ContextPoisoned)?, self.t)
    }
    pub fn into_values(self) -> Result<Box<[f32]>> {
        self.owner.validate()?;
        let words = self.owner.output_words(self.t);
        let mut all = Vec::new();
        all.try_reserve_exact(words * 4).map_err(|_| Error::HostAllocation)?;
        all.resize(words * 4, 0);
        crate::qsa_prompt_kv::read_range(self.owner.output.as_ref().ok_or(Error::ContextPoisoned)?, 0, &mut all)?;
        let mut values = Vec::new();
        values.try_reserve_exact(words).map_err(|_| Error::HostAllocation)?;
        for b in all[..words * 4].chunks_exact(4) {
            values.push(f32::from_le_bytes(b.try_into().map_err(|_| Error::InvalidSize)?));
        }
        Ok(values.into_boxed_slice())
    }
}

/// Grid of the prompt attention's input and output guards (claude/ledger). Both are grid-stride loops over `t * 6144`
/// floats (and the id-order scan over `t` rows); the literal 64 blocks left 100+ SMs idle and cost 1.8 + 1.0 ms per QSA
/// layer of an 8192-token chunk. Any grid gives the same status words (an OR of the same per-element conditions);
/// `LELEKA_PREFILL_GUARD_GRID=64` restores it.
pub(crate) fn guard_grid(t: usize) -> u32 {
    crate::settings::PREFILL_GUARD_GRID.get().unwrap_or_else(|| ((t * 6144).div_ceil(256 * 4)).clamp(64, 2048) as u32)
}
