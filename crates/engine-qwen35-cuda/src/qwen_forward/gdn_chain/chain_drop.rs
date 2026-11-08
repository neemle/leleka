//! Moved out of the parent module by STRA-338: impl Drop_for_Chain.

#[allow(unused_imports)]
use super::*;

impl Drop for Chain<'_> {
    fn drop(&mut self) {
        let _ = self.drain();
    }
}
