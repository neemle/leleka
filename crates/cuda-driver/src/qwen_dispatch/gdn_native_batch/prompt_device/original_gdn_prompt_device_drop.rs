//! Drop of the original GDN prompt device: closes it and ignores the result.

use super::OriginalGdnPromptDevice;

impl Drop for OriginalGdnPromptDevice<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
