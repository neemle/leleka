//! The residuals a step hands to the oracle capture (test builds) and to an explicit MTP caller.

use super::{Error, InjectedResidual, Result};
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use crate::qwen_forward::oracle_capture;

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(super) fn capture_input(input: &crate::qwen_forward::input::InputReady) -> Result<()> {
    if oracle_capture::enabled() {
        oracle_capture::stage_f32(-1, "input_residual", input.streams().values())?;
        oracle_capture::stage_f32(
            -1,
            "embedding",
            input.streams().values().get(..2560).ok_or(Error::InvalidDimension)?,
        )?;
    }
    Ok(())
}

/// Copy the pre-output four-stream residual for an explicit MTP caller.
pub(super) fn capture_streams(final_residual: &InjectedResidual) -> Result<Box<[f32]>> {
    let mut owned = Vec::new();
    owned.try_reserve_exact(10240).map_err(|_| Error::InputAllocation)?;
    owned.extend_from_slice(final_residual.streams());
    Ok(owned.into_boxed_slice())
}
