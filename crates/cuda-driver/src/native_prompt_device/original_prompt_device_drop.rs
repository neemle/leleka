//! Drop for OriginalPromptDevice: closes the device's modules and buffers if the owner did not call close.

use super::OriginalPromptDevice;

impl Drop for OriginalPromptDevice<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
