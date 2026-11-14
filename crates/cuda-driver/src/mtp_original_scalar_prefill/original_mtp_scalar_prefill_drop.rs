//! Implements `Drop for OriginalMtpScalarPrefill`.
//! Split out of `scalar` to keep its files under the line limit.

use super::OriginalMtpScalarPrefill;

impl Drop for OriginalMtpScalarPrefill<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
