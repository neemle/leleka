//! Implements `Drop for OriginalMtpPrefill`.
//! Split out of `prefill` to keep its files under the line limit.

use super::OriginalMtpPrefill;

impl Drop for OriginalMtpPrefill<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
