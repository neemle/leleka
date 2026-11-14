//! Graph-resource access to the head rows (OriginalNativeHeadGraphResources), NativeHeadProjectionFlight wait/drop
//! that poison the head on a failed drain, and a probe of whether the three native head PTX assets are sealed.

use super::{
    NativeHeadProjectionFlight, OriginalNativeHeadGraphResources, OriginalNativeHeadRows, Result, iq_asset,
    native_asset, sampler_asset,
};

impl<'ctx> OriginalNativeHeadGraphResources<'ctx> for OriginalNativeHeadRows<'ctx> {
    fn native_head_rows(&self) -> Result<&OriginalNativeHeadRows<'ctx>> {
        Ok(self)
    }
    fn native_head_rows_mut(&mut self) -> Result<&mut OriginalNativeHeadRows<'ctx>> {
        Ok(self)
    }
}
impl NativeHeadProjectionFlight<'_, '_> {
    pub fn wait(mut self) -> Result<()> {
        let op = self.stream.synchronize();
        if op.is_ok() {
            self.active = false;
            self.commands.take();
        } else {
            self.head.inner.failed.set(true);
            if let Some(c) = self.commands.take() {
                std::mem::forget(c);
            }
        }
        op
    }
}
impl Drop for NativeHeadProjectionFlight<'_, '_> {
    fn drop(&mut self) {
        if self.active && self.stream.synchronize().is_err() {
            self.head.inner.failed.set(true);
            if let Some(c) = self.commands.take() {
                std::mem::forget(c);
            }
        }
    }
}

/// Sealed-state of the three compiled native-head assets (`NATIVE`, `IQ`, `SAMPLER`). Probe only:
/// it allocates nothing and creates no kernel; the owners still refuse an unsealed asset themselves.
pub(crate) fn head_assets_sealed() -> [(&'static str, bool); 3] {
    [
        ("native_head.native", native_asset().is_some()),
        ("native_head.iq", iq_asset().is_some()),
        ("native_head.sampler", sampler_asset().is_some()),
    ]
}
