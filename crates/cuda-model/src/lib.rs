//! Pure host-side models of the CUDA driver crate (`leleka-cuda-driver`), split out by STRA-338 S24.
//!
//! Nothing here touches the CUDA Driver API, a context, a device buffer, FFI or PTX: the error type, the closed
//! projection formats and geometries, the serving context value, the planners and the pure halves of the
//! Original kernels. The driver re-exports every public item at its old path, so `leleka_cuda_driver::...` paths do
//! not change. The `.cu`/`.ptx` sources and oracle fixtures that some tests check stay with the driver.
#![forbid(unsafe_code)]

/// The text of a file of the sibling `leleka-cuda-driver` crate (its `.cu` sources and oracle fixtures), for the tests
/// that pin a model to the kernel source or to the golden output it restates.
#[cfg(test)]
macro_rules! driver_source {
    ($relative:literal) => {
        include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../cuda-driver/", $relative))
    };
}

mod bringup_trace;
pub mod command_profile;
pub mod device_arena;
pub mod draft_check_batch;
pub mod env_switch;
mod error;
mod error_messages;
pub mod host_profile;
pub mod mmq_original_prefill_misc;
pub mod native_flash_attn;
pub mod original_expert_slots;
pub mod original_mtp_loader;
pub mod original_prefill_schedule;
mod projection;
pub mod qsa_prompt_attention_select;
pub mod ring_prefetch;
pub mod s_gemv_legacy;
pub mod serving_context;
mod shapes;

pub use bringup_trace::{bringup_trace_enabled, driver_errors_traced};
pub use error::{Error, Result};
pub use leleka_model_profile::{DraftKind, DraftShape, DraftTensor};
pub use projection::{DenseFormat, ProjectionKind, ProjectionSpec, RoutedFormat};
pub use shapes::{Bf16ProjectionShape, Q5KProjectionShape, Q6KProjectionShape};
