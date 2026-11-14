//! Drop glue of the loaded MTP actor: dropping it closes the device resources it still holds, ignoring close errors.

use super::OriginalMtpActor;

impl Drop for OriginalMtpActor<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
