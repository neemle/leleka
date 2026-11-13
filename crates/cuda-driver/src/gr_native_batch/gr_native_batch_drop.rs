//! Implements `Drop for GrNativeBatch`.
//! Split out of `gr_native_batch` to keep its files under the line limit.

#[allow(unused_imports)]
use super::*;

impl Drop for GrNativeBatch<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
