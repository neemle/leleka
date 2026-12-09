//! The geometry of the expert tier probe: the shape the probe's verifier bank is sized for.
use leleka_model_profile::FLASH_NEXT;
use crate::original_verify::{OriginalVerifyExtent, OriginalVerifyGeometry};

/// The probe geometry: the model's MoE shape with a small context and vocabulary (no head runs here).
pub fn expert_probe_geometry(max_t: usize, max_expert_blob: usize) -> OriginalVerifyGeometry {
    let extent = OriginalVerifyExtent { max_t, max_cells: 256, max_expert_blob };
    OriginalVerifyGeometry { vocabulary: 1024, ..OriginalVerifyGeometry::of_model(FLASH_NEXT.geometry.dims(), extent) }
}
