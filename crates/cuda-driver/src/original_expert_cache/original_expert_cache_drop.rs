//! Implements `Drop for OriginalExpertCache`.
//! Split out of `original_expert_cache` to keep its files under the line limit.

#[allow(unused_imports)]
use super::*;

impl Drop for OriginalExpertCache<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
