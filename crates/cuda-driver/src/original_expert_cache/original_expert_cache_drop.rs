//! Moved out of the parent module by STRA-338: impl Drop_for_OriginalExpertCache.

#[allow(unused_imports)]
use super::*;

impl Drop for OriginalExpertCache<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
