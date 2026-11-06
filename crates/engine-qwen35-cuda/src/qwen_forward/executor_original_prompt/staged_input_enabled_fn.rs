//! Moved out of the parent module by STRA-338: fn staged_input_enabled.

#[allow(unused_imports)]
use super::*;

/// `LELEKA_PREFILL_STAGED_INPUT=0` keeps the per-token host path of the KAR inputs (the A/B arm).
pub(super) fn staged_input_enabled() -> bool {
    crate::settings::process().kv.prefill_staged_input
}
