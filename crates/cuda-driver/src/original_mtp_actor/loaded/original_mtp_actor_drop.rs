//! Implements `Drop for OriginalMtpActor`.
//! Split out of `loaded` to keep its files under the line limit.

use super::OriginalMtpActor;

impl Drop for OriginalMtpActor<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
