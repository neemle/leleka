//! Moved out of the parent module by STRA-338: impl fmt_Debug_for, impl Drop_for_PleReader.

#[allow(unused_imports)]
use super::*;


impl fmt::Debug for PleReader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PleReader")
            .field("rows", &self.shared.cfg.n_rows)
            .field("workers", &self.workers.len())
            .finish()
    }
}

impl Drop for PleReader {
    fn drop(&mut self) {
        self.close();
    }
}
