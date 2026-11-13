//! Implements `Drop for OriginalSampler`. Functions: `sampler_asset_sealed`.
//! Split out of `original_sampler` to keep its files under the line limit.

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
