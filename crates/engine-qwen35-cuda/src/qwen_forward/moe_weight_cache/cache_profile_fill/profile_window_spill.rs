//! The device bytes the prefill MoE micro-window keeps live next to the pinned pool (the live prefill owners and the
//! GDN chunk charge), optionally raised by a reusable spill floor. The profile planners reserve this much beyond the
//! pinned prefix.

use super::{Error, Result};
use crate::qwen_forward::gdn::{GdnShape, chunk_device::chunk_device_charge};

// Complete simultaneously live prefill owners; reserve is additive.
pub(super) fn profile_window_spill() -> Result<usize> {
    64usize
        .checked_mul(10 * 2560 * 4 + 10240 + 2884 + 3 * 640 * 4 + 2560 * 4 + 720)
        // The ordinary prefill GDN chunk keeps both full state owners
        // and its status word live through this MoE micro-window.
        .and_then(|n| n.checked_add(chunk_device_charge(GdnShape::FLASH_NEXT)))
        .and_then(|n| n.checked_add(2 * 1024 * 1024))
        .ok_or(Error::Overflow)
}

// No allocation or device capability: retain the whole existing window margin.
pub(super) fn profile_window_spill_with_floor(reusable_spill_floor: usize) -> Result<usize> {
    profile_window_spill()?.checked_add(reusable_spill_floor).ok_or(Error::Overflow)
}
