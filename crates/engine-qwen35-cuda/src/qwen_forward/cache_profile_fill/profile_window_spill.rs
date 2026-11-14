//! Functions: `profile_window_spill`, `profile_window_spill_with_floor`.
//! Split out of `cache_profile_fill` to keep its files under the line limit.

use super::{Error, Result};
#[cfg(test)]
use super::ProfileWitness;

// Complete simultaneously live prefill owners; reserve is additive.
pub(super) fn profile_window_spill() -> Result<usize> {
    64usize
        .checked_mul(10 * 2560 * 4 + 10240 + 2884 + 3 * 640 * 4 + 2560 * 4 + 720)
        // The ordinary prefill GDN chunk keeps both full state owners
        // and its status word live through this MoE micro-window.
        .and_then(|n| n.checked_add(crate::qwen_forward::gdn::chunk_device::CHUNK_DEVICE_CHARGE))
        .and_then(|n| n.checked_add(2 * 1024 * 1024))
        .ok_or(Error::Overflow)
}

// No allocation or device capability: retain the whole existing window margin.
pub(super) fn profile_window_spill_with_floor(reusable_spill_floor: usize) -> Result<usize> {
    profile_window_spill()?.checked_add(reusable_spill_floor).ok_or(Error::Overflow)
}
