//! Moved out of the parent module by STRA-338: impl Drop_for_GrNativeBatch.

#[allow(unused_imports)]
use super::*;

impl Drop for GrNativeBatch<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
