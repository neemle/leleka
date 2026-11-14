//! GraphResources of the scalar prefill as a graph resource (context, ring, weights, buffer and mapped checks), plus
//! the Scratch layout of per-token buffer sizes and offsets, and the Context entry point original_mtp_scalar_prefill.

use super::{
    Context, Error, GraphResources, OriginalGraphResources, OriginalMtpScalarPrefill, Result, Scratch, aligned, checked,
};

impl crate::original_gpu_schedule::resources::Sealed for GraphResources<'_> {}
impl OriginalGraphResources for GraphResources<'_> {
    fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(c, self.context) {
            return Err(Error::ContextMismatch);
        }
        self.ring.validate_context(c)?;
        self.weights.validate_context(c)?;
        for b in [&self.scratch, &self.records, &self.status] {
            checked(c, b, b.bytes)?;
        }
        if self.mapped.try_borrow().map_err(|_| Error::InvalidQwenShape)?.is_none() {
            return Err(Error::ContextPoisoned);
        }
        Ok(())
    }
}
impl Scratch {
    pub(super) fn new(t: usize) -> Result<Self> {
        if !(1..=8).contains(&t) {
            return Err(Error::InvalidQwenShape);
        }
        let sizes = [
            t * 40960,
            t * 40960,
            t * 10240,
            t * 10240,
            t * 10240,
            t * 40960,
            t * 40960,
            t * 40960,
            t * 1280,
            t * 16,
            t * 16,
            t * 10240,
            t * 4,
            t * 16,
            t * 96,
            8 * 80 * 36,
        ];
        let mut offsets = [0; 16];
        let mut bytes = 0usize;
        for (i, n) in sizes.into_iter().enumerate() {
            offsets[i] = bytes;
            bytes = bytes.checked_add(aligned(n)?).ok_or(Error::InvalidSize)?;
        }
        Ok(Self { sizes, offsets, bytes })
    }
}
impl<'ctx> Context<'ctx> {
    pub fn original_mtp_scalar_prefill(
        &'ctx self,
        max_t: usize,
        prompt_cap: usize,
    ) -> Result<OriginalMtpScalarPrefill<'ctx>> {
        OriginalMtpScalarPrefill::new(self, max_t, prompt_cap)
    }
}
