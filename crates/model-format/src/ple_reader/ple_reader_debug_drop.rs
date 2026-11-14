//! Debug output and shutdown of PleReader: Debug shows rows and worker count, and Drop closes the reader
//! (stops its workers).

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
