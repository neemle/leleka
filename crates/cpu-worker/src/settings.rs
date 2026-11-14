//! The only place of this crate that reads the process environment: the operator's logging switches, as typed values.

/// `LELEKA_SLOT_LOG` is set: print the slot reuse decisions.
pub(crate) fn slot_log_enabled() -> bool {
    std::env::var_os("LELEKA_SLOT_LOG").is_some()
}

/// `LELEKA_SPECULATION_LOG` is set: print the speculation diagnostics line after each generation.
pub(crate) fn speculation_log_enabled() -> bool {
    std::env::var_os("LELEKA_SPECULATION_LOG").is_some()
}
