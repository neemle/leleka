//! Moved out of the parent module by STRA-338: impl GrNativeBatch.

#[allow(unused_imports)]
use super::*;

#[path = "impl_grnativebatch/native_command_drain.rs"]
mod native_command_drain;
#[path = "impl_grnativebatch/native_gemm_launch.rs"]
mod native_gemm_launch;
#[path = "impl_grnativebatch/native_inject.rs"]
mod native_inject;
