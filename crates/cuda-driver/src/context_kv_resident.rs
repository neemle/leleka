//! The resident KV window of a Context (`--kv-resident N`, the Original's `qsa_set_kv_resident`): the cell count its
//! streamed QSA owners keep in VRAM. It belongs to the Context, not to the process: every owner sizes its pool from
//! the value when it is created, so an owner created before the window is set keeps the default window consistently.

use super::{Context, Error, Result};
use crate::serving_context::{KV_RESIDENT_DEFAULT_CELLS, geometry};

impl Context<'_> {
    /// Fix the resident KV window of this context. `0` keeps the whole context resident; a positive count is raised to
    /// `qsa_kv_resident_min()` (20480) and rounded up to whole pages. The first call wins; a later call must request
    /// the same count.
    pub fn configure_kv_resident(&self, cells: usize) -> Result<()> {
        geometry().resident_pages_for(cells).map_err(|_| Error::InvalidDriverValue("resident KV window"))?;
        match self.retained.kv_resident.get() {
            Some(set) if set != cells => {
                Err(Error::InvalidDriverValue("resident KV window already configured differently"))
            }
            _ => {
                self.retained.kv_resident.set(Some(cells));
                Ok(())
            }
        }
    }

    /// Resident pages (VRAM slots) a new streamed QSA owner of this context allocates.
    pub(crate) fn kv_resident_pages(&self) -> Result<usize> {
        geometry()
            .resident_pages_for(self.retained.kv_resident.get().unwrap_or(KV_RESIDENT_DEFAULT_CELLS))
            .map_err(|_| Error::InvalidDriverValue("resident KV window"))
    }
}
