//! Drop of a `Chain`: drains it, so slots go back to their pools or are freed even when a step bails out early.

use super::Chain;

impl Drop for Chain<'_> {
    fn drop(&mut self) {
        let _ = self.drain();
    }
}
