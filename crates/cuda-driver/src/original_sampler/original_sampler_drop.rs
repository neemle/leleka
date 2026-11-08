//! Moved out of the parent module by STRA-338: impl Drop_for_OriginalSampler, fn sampler_asset_sealed.

#[allow(unused_imports)]
use super::*;

impl Drop for OriginalSampler<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}

/// Sealed-state of the compiled Original sampler asset (probe only; see `native_head::head_assets_sealed`).
pub(crate) fn sampler_asset_sealed() -> bool {
    asset().is_some()
}
