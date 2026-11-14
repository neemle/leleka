//! Drop of OriginalMtpScalarPrefill: closes the prefill (releasing device buffers, modules and stream) best-effort.

use super::OriginalMtpScalarPrefill;

impl Drop for OriginalMtpScalarPrefill<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
