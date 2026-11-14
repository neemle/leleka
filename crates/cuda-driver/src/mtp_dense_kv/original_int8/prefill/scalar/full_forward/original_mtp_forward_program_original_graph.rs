//! Marks OriginalMtpForwardProgram as a graph resource: validates its context, tail, ring, buffers and mapped owner.

use super::{Context, Error, OriginalGraphResources, OriginalMtpForwardProgram, Result, checked};

impl crate::original_gpu_schedule::resources::Sealed for OriginalMtpForwardProgram<'_> {}
impl OriginalGraphResources for OriginalMtpForwardProgram<'_> {
    fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(c, self.context) {
            return Err(Error::ContextMismatch);
        }
        self.tail.validate(c)?;
        self.ring.validate_context(c)?;
        for b in [&self.owners.scratch, &self.owners.status, &self.owners.records] {
            checked(c, b, b.bytes)?;
        }
        if self.owners.mapped.try_borrow().map_err(|_| Error::InvalidQwenShape)?.is_none() {
            return Err(Error::ContextPoisoned);
        }
        Ok(())
    }
}
