//! Implements `Debug for PleReader`, `Drop for PleReader`.
//! Split out of `ple_reader` to keep its files under the line limit.

use super::{PleReader, fmt};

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
