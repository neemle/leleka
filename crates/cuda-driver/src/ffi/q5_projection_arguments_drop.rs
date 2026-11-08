//! Moved out of the parent module by STRA-338: impl Drop_for_Q5ProjectionArguments, impl Drop_for_MatvecArguments.

#[allow(unused_imports)]
use super::*;

impl Drop for Q5ProjectionArguments {
    fn drop(&mut self) {
        // SAFETY: uniquely reconstructed before launch or after confirmed sync.
        unsafe { drop(Box::from_raw(self.storage.as_ptr())) }
    }
}
impl Drop for MatvecArguments {
    fn drop(&mut self) {
        // SAFETY: reconstructed exactly once before launch or after successful
        // completion. The caller permanently forgets this owner on sync fault.
        unsafe {
            drop(Box::from_raw(self.storage.as_ptr()));
        }
    }
}
