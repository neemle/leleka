//! Independent Qwen runtime. CUDA state stays inside its dedicated owner thread.

/// Bring-up tracing: `LELEKA_BRINGUP_TRACE` set (any value) enables the `DBG`/`PROBE` diagnostics on stderr.
/// Off by default so production serving prints nothing extra.
pub(crate) fn bringup_trace_enabled() -> bool {
    leleka_cuda_driver::bringup_trace_enabled()
}
/// A driver error is printed when `LELEKA_BRINGUP_TRACE` or `LELEKA_TRACE_DRIVER_ERRORS` is set.
pub(crate) fn driver_errors_traced() -> bool {
    leleka_cuda_driver::driver_errors_traced()
}
macro_rules! bringup_trace {
    ($($arg:tt)*) => {
        if $crate::bringup_trace_enabled() {
            eprintln!($($arg)*);
        }
    };
}
pub(crate) use bringup_trace;

pub mod backend;
pub(crate) mod idle_sweep;
pub(crate) mod load_clock;
pub(crate) mod settings;
pub use leleka_context::{context_policy, memory_plan, rope_scaling};
pub mod conversation;
pub use leleka_engine_core::prefix_cache;
pub mod experimental;
pub(crate) mod host_profile;
pub(crate) mod memory_governor;
pub(crate) mod ple_source;
#[cfg_attr(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")), allow(dead_code))]
pub(crate) mod serve_meta;
pub mod serve_tuning;

#[cfg(feature = "preview-path")]
pub use backend::spawn_backend_observed_native_integer_iq3_windowed256_retained_gr;
#[cfg(feature = "preview-path")]
pub use backend::spawn_backend_observed_native_resident_mmq;
#[cfg(feature = "preview-path")]
pub use backend::spawn_backend_observed_windowed256_retained_gr;

pub(crate) mod model_binding;
pub(crate) mod qwen_forward;
pub mod serving;
