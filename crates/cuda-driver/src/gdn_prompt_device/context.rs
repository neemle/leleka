//! Methods of `Context`: `original_gdn_prompt_device`, `original_gdn_prompt_device_with`.
//! Split out of `prompt_device` to keep its files under the line limit.

use super::{Context, GdnPromptOptions, OriginalGdnPromptDevice, Result};

impl<'ctx> Context<'ctx> {
    pub fn original_gdn_prompt_device(
        &'ctx self,
        capacity: usize,
        profile: crate::GrNativeProfile,
    ) -> Result<OriginalGdnPromptDevice<'ctx>> {
        self.original_gdn_prompt_device_with(capacity, profile, GdnPromptOptions::default())
    }
    /// `original_gdn_prompt_device` with the operator's options (all off by default).
    pub fn original_gdn_prompt_device_with(
        &'ctx self,
        capacity: usize,
        profile: crate::GrNativeProfile,
        options: GdnPromptOptions,
    ) -> Result<OriginalGdnPromptDevice<'ctx>> {
        OriginalGdnPromptDevice::new(self, (capacity, profile), options)
    }
}
