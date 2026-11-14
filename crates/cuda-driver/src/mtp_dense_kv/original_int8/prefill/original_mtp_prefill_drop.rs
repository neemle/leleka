//! Drop of OriginalMtpPrefill: closes the prefill (releasing its device buffers and modules) on a best-effort basis.

use super::OriginalMtpPrefill;

impl Drop for OriginalMtpPrefill<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
