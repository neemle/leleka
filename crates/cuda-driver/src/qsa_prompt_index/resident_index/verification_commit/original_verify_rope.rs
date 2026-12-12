//! Validation of the retained RoPE constants and tables of the verifier: scalars finite and in range, the angle
//! tables and position buffer whole and sized for the capacity, and the buffer overlap tests.

use super::{Context, DeviceBuffer, DeviceRef, Error, OriginalVerifyRope, Result};

/// Bytes of one row of the retained positions table: three i32 words.
pub(super) const POSITION_ROW_BYTES: usize = 3 * 4;

impl OriginalVerifyRope<'_> {
    pub(super) fn validate(&self, c: &Context<'_>, capacity: usize) -> Result<()> {
        self.validate_scalars()?;
        if let Some(p) = &self.positions {
            whole(c, p, capacity * POSITION_ROW_BYTES)?;
        }
        if let Some((cos, sin, n)) = &self.angles {
            validate_angles(c, (cos, sin), *n)?;
        }
        Ok(())
    }
    /// Every RoPE constant is finite and the scales and magnitude are in range.
    fn validate_scalars(&self) -> Result<()> {
        for v in [self.theta_scale, self.freq_scale, self.corr_low, self.corr_high, self.ext_factor, self.magnitude] {
            if !v.is_finite() {
                return Err(Error::InvalidQwenShape);
            }
        }
        if self.theta_scale <= 0.0 || self.freq_scale <= 0.0 || self.ext_factor < 0.0 || self.magnitude <= 0.0 {
            return Err(Error::InvalidQwenShape);
        }
        Ok(())
    }
}
/// The `n` retained cos and sin rows are whole, exactly sized and disjoint.
fn validate_angles(c: &Context<'_>, (cos, sin): (&DeviceRef<'_>, &DeviceRef<'_>), n: usize) -> Result<()> {
    if n == 0 || n > i32::MAX as usize {
        return Err(Error::InvalidSize);
    }
    let bytes = n.checked_mul(32 * 4).ok_or(Error::InvalidSize)?;
    whole(c, cos, bytes)?;
    whole(c, sin, bytes)?;
    if overlaps(cos, sin)? {
        return Err(Error::OutputAliasesInput);
    }
    Ok(())
}
pub(super) fn whole(c: &Context<'_>, b: &DeviceBuffer<'_>, bytes: usize) -> Result<u64> {
    if !std::ptr::eq(c, b.context) {
        return Err(Error::ContextMismatch);
    }
    if b.len() != bytes {
        return Err(Error::ShapeMismatch { expected: bytes, actual: b.len() });
    }
    let h = b.handle.ok_or(Error::ContextPoisoned)?;
    h.validate_projection_extent(bytes, 4)?;
    Ok(h.qwen_address())
}
pub(super) fn overlaps(a: &DeviceBuffer<'_>, b: &DeviceBuffer<'_>) -> Result<bool> {
    Ok(a.handle.ok_or(Error::ContextPoisoned)?.overlaps(a.len(), b.handle.ok_or(Error::ContextPoisoned)?, b.len()))
}
