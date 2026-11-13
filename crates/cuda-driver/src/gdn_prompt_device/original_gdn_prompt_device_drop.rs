//! Implements `Drop for OriginalGdnPromptDevice`.
//! Split out of `prompt_device` to keep its files under the line limit.

#[allow(unused_imports)]
use super::*;

impl Drop for OriginalGdnPromptDevice<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
