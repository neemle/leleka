//! The geometry of the expert tier probe: the shape the probe's verifier bank is sized for.
use crate::original_verify::{OriginalVerifyExtent, OriginalVerifyGeometry};
use leleka_model_profile::{FLASH_NEXT, KernelSet};

/// The probe geometry: the model's MoE shape with a small context and vocabulary (no head runs here).
pub fn expert_probe_geometry(max_t: usize, max_expert_blob: usize) -> OriginalVerifyGeometry {
    expert_probe_geometry_of(&FLASH_NEXT, max_t, max_expert_blob)
}

/// `expert_probe_geometry` of the model of a kernel set.
pub(super) fn expert_probe_geometry_of(
    set: &KernelSet,
    max_t: usize,
    max_expert_blob: usize,
) -> OriginalVerifyGeometry {
    let staging_blobs = OriginalVerifyExtent::staging_blobs_of(set, max_t);
    let extent = OriginalVerifyExtent { max_t, max_cells: 256, max_expert_blob, staging_blobs };
    OriginalVerifyGeometry { vocabulary: 1024, ..OriginalVerifyGeometry::of_model(set.geometry.dims(), extent) }
}
