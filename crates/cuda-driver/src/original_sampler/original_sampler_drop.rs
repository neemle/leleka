//! Drop glue of the Original sampler (closes its device resources) and the probe for a sealed PTX asset.

use super::{OriginalSampler, asset};

impl Drop for OriginalSampler<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}

/// Sealed-state of the compiled Original sampler asset (probe only; see `native_head::head_assets_sealed`).
pub(crate) fn sampler_asset_sealed() -> bool {
    asset().is_some()
}
