//! Moved out of the parent module by STRA-338: impl crate_original_gpu_schedule_resources, impl
//! OriginalGraphResources_for_OriginalMtpForwardProgram.

#[allow(unused_imports)]
use super::*;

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
