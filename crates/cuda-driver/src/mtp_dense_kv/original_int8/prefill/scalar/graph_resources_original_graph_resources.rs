//! GraphResources of the scalar prefill as a graph resource (context, ring, weights, buffer and mapped checks), plus
//! the Scratch layout of per-token buffer sizes and offsets, and the Context entry point original_mtp_scalar_prefill.

use super::{
    Context, DraftShape, Error, GraphResources, OriginalGraphResources, OriginalMtpScalarPrefill, Result, Scratch,
    aligned, checked, physical_layout::POS_ROW_BYTES,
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
    pub(super) fn new(t: usize, shape: &DraftShape) -> Result<Self> {
        if !(1..=8).contains(&t) {
            return Err(Error::InvalidQwenShape);
        }
        let sizes = Self::role_sizes(t, shape);
        let mut offsets = [0; 16];
        let mut bytes = 0usize;
        for (i, n) in sizes.into_iter().enumerate() {
            offsets[i] = bytes;
            bytes = bytes.checked_add(aligned(n)?).ok_or(Error::InvalidSize)?;
        }
        Ok(Self { sizes, offsets, bytes })
    }
    /// The sixteen scratch roles of `t` rows, in bytes.
    fn role_sizes(t: usize, shape: &DraftShape) -> [usize; 16] {
        let (n, hw) = (shape.n, shape.hc_width());
        let (hc, lr) = (shape.hc, shape.hc_lr);
        [
            t * 4 * hw,
            t * 4 * hw,
            t * 4 * n,
            t * 4 * n,
            t * 4 * n,
            t * 4 * hw,
            t * 4 * hw,
            t * 4 * hw,
            t * 4 * lr,
            t * 4 * hc,
            t * 4 * hc,
            t * 4 * n,
            t * 4,
            t * 4 * hc,
            t * POS_ROW_BYTES,
            8 * (n / 32) * 36,
        ]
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
