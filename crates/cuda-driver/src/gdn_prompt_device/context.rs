//! Moved out of the parent module by STRA-338: impl Context.

#[allow(unused_imports)]
use super::*;

impl<'ctx> Context<'ctx> {
    pub fn original_gdn_prompt_device(
        &'ctx self,
        capacity: usize,
        profile: crate::GrNativeProfile,
    ) -> Result<OriginalGdnPromptDevice<'ctx>> {
        OriginalGdnPromptDevice::new(self, capacity, profile)
    }
}
