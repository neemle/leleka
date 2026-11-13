//! Implements `Drop for Chain`.
//! Split out of `chain` to keep its files under the line limit.

#[allow(unused_imports)]
use super::*;

impl Drop for Chain<'_> {
    fn drop(&mut self) {
        let _ = self.drain();
    }
}
