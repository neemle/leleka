//! Implements `Drop for Ring`.
//! Split out of `copy_ring` to keep its files under the line limit.

#[allow(unused_imports)]
use super::*;

impl Drop for Ring<'_, '_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
