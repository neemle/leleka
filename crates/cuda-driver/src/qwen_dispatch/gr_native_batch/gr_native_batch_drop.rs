//! Drop of the native GR batch: closes it and ignores the result.

use super::GrNativeBatch;

impl Drop for GrNativeBatch<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
