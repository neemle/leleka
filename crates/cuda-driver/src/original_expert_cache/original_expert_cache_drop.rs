//! Drop for OriginalExpertCache: closes the cache (drains copies, releases the arena) if the owner did not close it.

use super::OriginalExpertCache;

impl Drop for OriginalExpertCache<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
