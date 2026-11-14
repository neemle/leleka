//! Implements `Drop for Chain`.
//! Split out of `chain` to keep its files under the line limit.

use super::Chain;

impl Drop for Chain<'_> {
    fn drop(&mut self) {
        let _ = self.drain();
    }
}
