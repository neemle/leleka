//! The serving context of a Context: the cell count its buffers are sized from and the RoPE constants of its rotating
//! kernels (fixed when the context is created), and the resident KV window its streamed QSA owners keep in VRAM
//! (`--kv-resident N`, the Original's `qsa_set_kv_resident`). Both belong to the Context, not to the process: every
//! owner sizes its pool from the value when it is created, so an owner created before the window is set keeps the
//! default window consistently.

use super::{Context, Error, Result};
use crate::serving_context::{KV_RESIDENT_DEFAULT_CELLS, ServingContext};
use leleka_context::geometry::QsaGeometry;

impl Context<'_> {
    /// The serving context this context was created for.
    pub fn serving(&self) -> &ServingContext {
        &self.retained.serving
    }

    /// The geometry every context-linear size of this context is derived from.
    pub fn serving_geometry(&self) -> QsaGeometry {
        self.retained.serving.geometry
    }

    /// The model widths of this context: those of the kernel set it was created for.
    pub fn dims(&self) -> leleka_model_profile::Dims {
        self.retained.serving.kernel_set.geometry.dims()
    }

    /// Fix the resident KV window of this context. The first call wins; a later call must request the same count.
    pub fn configure_kv_resident(&self, cells: usize) -> Result<()> {
        self.serving().resident_pages_for(cells)?;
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
    /// The resident KV window this context was configured with (`None`: not yet, a stack opens it).
    pub fn configured_kv_resident(&self) -> Option<usize> {
        self.retained.kv_resident.get()
    }
    pub(crate) fn kv_resident_pages(&self) -> Result<usize> {
        self.serving().resident_pages_for(self.retained.kv_resident.get().unwrap_or(KV_RESIDENT_DEFAULT_CELLS))
    }
}
