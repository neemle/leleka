//! The bring-up tracing switch shared by the driver's `bringup_trace!` macro and the command profile.

/// Bring-up tracing: `LELEKA_BRINGUP_TRACE` set (any value) enables the `DBG`/`PROBE` diagnostics on stderr.
/// Off by default so production serving prints nothing extra.
#[inline]
pub fn bringup_trace_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::settings::var_os("LELEKA_BRINGUP_TRACE").is_some())
}
