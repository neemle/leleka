//! Drop of the Q5 projection and matvec argument blocks: the boxed storage is freed once, and only when the
//! launch never started or completed; after an uncertain sync the owner is forgotten and the block leaks on purpose.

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
