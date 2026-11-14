//! Implements `Drop for Q5ProjectionArguments`, `Drop for MatvecArguments`.
//! Split out of `ffi` to keep its files under the line limit.

use super::{MatvecArguments, Q5ProjectionArguments};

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
