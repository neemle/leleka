//! The bring-up tracing switch shared by the driver's `bringup_trace!` macro and the command profile.

use crate::env_switch::{EnvSwitch, rules};

/// Bring-up tracing: `LELEKA_BRINGUP_TRACE` set (any value) enables the `DBG`/`PROBE` diagnostics on stderr.
/// Off by default so production serving prints nothing extra.
#[inline]
pub fn bringup_trace_enabled() -> bool {
    static BRINGUP_TRACE: EnvSwitch = EnvSwitch::new("LELEKA_BRINGUP_TRACE", rules::is_set);
    BRINGUP_TRACE.get()
}
