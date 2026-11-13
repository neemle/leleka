//! Functions: `staged_input_enabled`.
//! Split out of `original_prompt` to keep its files under the line limit.

#[allow(unused_imports)]
use super::*;

/// `LELEKA_PREFILL_STAGED_INPUT=0` keeps the per-token host path of the KAR inputs (the A/B arm).
pub(super) fn staged_input_enabled() -> bool {
    crate::settings::process().kv.prefill_staged_input
}
