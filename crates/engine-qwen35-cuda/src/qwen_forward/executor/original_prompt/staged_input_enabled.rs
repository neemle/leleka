//! The `prefill_staged_input` switch: staged chunk input, or the per-token host path of the KAR inputs (the A/B arm).


/// `LELEKA_PREFILL_STAGED_INPUT=0` keeps the per-token host path of the KAR inputs (the A/B arm).
pub(super) fn staged_input_enabled() -> bool {
    crate::settings::process().kv.prefill_staged_input
}
