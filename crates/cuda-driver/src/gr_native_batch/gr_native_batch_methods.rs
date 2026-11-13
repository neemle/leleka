//! Groups the submodules `native_command_drain`, `native_gemm_launch`, `native_inject`.
//! Split out of `gr_native_batch` to keep its files under the line limit.

#[allow(unused_imports)]
use super::*;

#[path = "gr_native_batch_methods/native_command_drain.rs"]
mod native_command_drain;
#[path = "gr_native_batch_methods/native_gemm_launch.rs"]
mod native_gemm_launch;
#[path = "gr_native_batch_methods/native_inject.rs"]
mod native_inject;
