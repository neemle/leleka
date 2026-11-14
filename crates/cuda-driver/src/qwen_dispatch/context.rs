//! Groups the submodules `context_gr_gate_mean_inject`, `gdn_ple_fixed_kernels`, `gdn_step_kernels` and 4 more.
//! Split out of `qwen_dispatch` to keep its files under the line limit.

use super::{
    Admission, Arguments, Asset, Backend, Context, DeviceBuffer, Error, FixedKernel, Operation, Result, admission,
    combine, execute, ffi, fixed_operands, owned_mtp_scratch, prepare_gr_read_set, prepare_pair, qwen_ffi,
    ranges_layout, unload,
};
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]

mod context_gr_gate_mean_inject;
mod gdn_ple_fixed_kernels;
mod gdn_step_kernels;
mod gr_read_chain;
mod mtp_dense_attention;
mod mtp_fixed_kernels;
mod qsa_fixed_kernels;
