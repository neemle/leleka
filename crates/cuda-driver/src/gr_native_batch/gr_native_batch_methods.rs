//! Moved out of the parent module by STRA-338: impl GrNativeBatch.

#[allow(unused_imports)]
use super::*;

#[path = "gr_native_batch_methods/native_command_drain.rs"]
mod native_command_drain;
#[path = "gr_native_batch_methods/native_gemm_launch.rs"]
mod native_gemm_launch;
#[path = "gr_native_batch_methods/native_inject.rs"]
mod native_inject;
