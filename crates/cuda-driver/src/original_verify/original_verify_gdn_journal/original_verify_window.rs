//! Geometry admission and residual-bank access of OriginalVerifyWindow for the MTP drafter, plus the probe that tells
//! whether the two verifier PTX assets are sealed.

use super::{ASSET, ASSET_SHA, Error, OriginalVerifyWindow, QSA_ASSET, QSA_ASSET_SHA, Result, handle, sealed_asset};

impl OriginalVerifyWindow<'_> {
    /// Structural geometry admission, not a numerical/session authority.
    pub(crate) fn validate_mtp_geometry(&self) -> Result<()> {
        self.validate_context(self.physical.context)?;
        let g = self.physical.layout.geometry;
        if g.hc != 4 || !(1..=8).contains(&self.rows) {
            return Err(Error::InvalidQwenShape);
        }
        Ok(())
    }
    /// Only cached MTP graph address comparison may use the retained old physical
    /// owner after a newer completed generation supersedes it. This method mints
    /// no current-window readiness and the new window must validate independently.
    pub(crate) fn retained_residual_address_for_mtp(&self) -> Result<u64> {
        self.physical.validate(self.physical.context)?;
        let s = self.physical.layout.span("R")?;
        let b = self.physical.arena.as_ref().ok_or(Error::ContextPoisoned)?;
        Ok(handle(b)?.checked_subspan(b.len(), s.offset, self.rows * self.residual_row_bytes())?.qwen_address())
    }
}

impl OriginalVerifyWindow<'_> {
    /// Current actual R scratch extent. Extra rows authorize only literal MTP
    /// draft_first repetition; they are NOT completed verifier rows or sampled IDs.
    pub(crate) fn actual_mtp_residual_bank(&self, rows: usize) -> Result<crate::ffi::BufferHandle> {
        self.validate_mtp_geometry()?;
        if rows == 0 || rows > self.physical.layout.geometry.max_t || rows > 8 {
            return Err(Error::InvalidQwenShape);
        }
        let s = self.physical.layout.span("R")?;
        let b = self.physical.arena.as_ref().ok_or(Error::ContextPoisoned)?;
        if rows * self.residual_row_bytes() > s.bytes {
            return Err(Error::InvalidSize);
        }
        handle(b)?.checked_subspan(b.len(), s.offset, rows * self.residual_row_bytes())
    }
    /// Bytes of one row of the residual bank: all streams.
    fn residual_row_bytes(&self) -> usize {
        let g = self.physical.layout.geometry;
        g.hc * g.n * 4
    }
}

/// Sealed-state of the two compiled verifier assets: the embedded PTX must match its pinned digest
/// (the same check `OriginalVerifyBank::new` performs). Probe only.
pub(crate) fn verify_assets_sealed() -> [(&'static str, bool); 2] {
    [
        ("original_verify", sealed_asset(ASSET, ASSET_SHA).is_ok()),
        ("original_verify_qsa", sealed_asset(QSA_ASSET, QSA_ASSET_SHA).is_ok()),
    ]
}
