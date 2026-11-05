//! Independent Qwen runtime. CUDA state stays inside its dedicated owner thread.


/// Bring-up tracing: `LELEKA_BRINGUP_TRACE` set (any value) enables the `DBG`/`PROBE` diagnostics on stderr.
/// Off by default so production serving prints nothing extra.
pub(crate) fn bringup_trace_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LELEKA_BRINGUP_TRACE").is_some())
}
macro_rules! bringup_trace {
    ($($arg:tt)*) => {
        if $crate::bringup_trace_enabled() {
            eprintln!($($arg)*);
        }
    };
}
pub(crate) use bringup_trace;

pub(crate) mod load_clock;
pub(crate) mod settings;
pub mod backend;
pub use leleka_context::{context_policy, memory_plan, rope_scaling};
pub mod conversation;
pub mod prefix_cache;
pub mod serve_tuning;
#[cfg_attr(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")), allow(dead_code))]
pub(crate) mod serve_meta;
pub(crate) mod memory_governor;
pub mod experimental;

pub use backend::spawn_backend_observed_native_integer_iq3_windowed256_retained_gr;
pub use backend::spawn_backend_observed_native_resident_mmq;
pub use backend::spawn_backend_observed_windowed256_retained_gr;

pub mod serving;
pub(crate) mod model_binding;
pub(crate) mod qwen_forward;
