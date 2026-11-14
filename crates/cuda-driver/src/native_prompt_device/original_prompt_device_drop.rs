//! Implements `Drop for OriginalPromptDevice`.
//! Split out of `native_prompt_device` to keep its files under the line limit.

use super::OriginalPromptDevice;

impl Drop for OriginalPromptDevice<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
