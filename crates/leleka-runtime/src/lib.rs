//! Independent Qwen runtime. CUDA state stays inside its dedicated owner thread.

pub mod backend;
pub mod context_policy;
pub mod memory_plan;
pub mod rope_scaling;

pub use backend::spawn_backend_observed_native_integer_iq3_windowed256_retained_gr;
pub use backend::spawn_backend_observed_native_resident_mmq;
pub use backend::spawn_backend_observed_windowed256_retained_gr;

pub(crate) mod model_binding;
pub(crate) mod qwen_forward;
