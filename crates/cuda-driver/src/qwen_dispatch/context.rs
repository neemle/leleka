//! Groups the submodules `context_gr_gate_mean_inject`, `gdn_ple_fixed_kernels`, `gdn_step_kernels` and 4 more.
//! Split out of `qwen_dispatch` to keep its files under the line limit.

use super::{
    Admission, Arguments, Asset, Backend, Context, DeviceBuffer, Error, FixedKernel, Operation, Result, admission,
    combine, execute, ffi, fixed_operands, owned_mtp_scratch, prepare_pair, qwen_ffi, ranges_layout, unload,
};
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
use super::prepare_gr_read_set;

#[path = "context/context_gr_gate_mean_inject.rs"]
mod context_gr_gate_mean_inject;
#[path = "context/gdn_ple_fixed_kernels.rs"]
mod gdn_ple_fixed_kernels;
#[path = "context/gdn_step_kernels.rs"]
mod gdn_step_kernels;
#[path = "context/gr_read_chain.rs"]
mod gr_read_chain;
#[path = "context/mtp_dense_attention.rs"]
mod mtp_dense_attention;
#[path = "context/mtp_fixed_kernels.rs"]
mod mtp_fixed_kernels;
#[path = "context/qsa_fixed_kernels.rs"]
mod qsa_fixed_kernels;
