//! Validated inputs of QSA prompt attention (Q, selected IDs and steps buffers with exact sizes for t rows) and the
//! Context constructors of QsaPromptAttention.

use super::{Context, DeviceBuffer, Error, QsaAttentionInputs, QsaPromptAttention, Result, checked};

impl<'loan, 'buffers> QsaAttentionInputs<'loan, 'buffers> {
    pub fn new(
        q: &'loan DeviceBuffer<'buffers>,
        ids: &'loan DeviceBuffer<'buffers>,
        steps: &'loan DeviceBuffer<'buffers>,
        t: usize,
    ) -> Result<Self> {
        if !(1..=8192).contains(&t) {
            return Err(Error::InvalidQwenShape);
        }
        checked(q.context, q, t * 6144 * 4)?;
        checked(q.context, ids, t * 2051 * 4)?;
        checked(q.context, steps, t * 4 * 4)?;
        Ok(Self { q, ids, steps, t })
    }
}
impl Context<'_> {
    pub fn qsa_prompt_attention(&self) -> Result<QsaPromptAttention<'_>> {
        QsaPromptAttention::new(self)
    }
    pub fn qsa_prompt_attention_for_capacity(&self, capacity: usize) -> Result<QsaPromptAttention<'_>> {
        QsaPromptAttention::new_capacity(self, capacity)
    }
}
