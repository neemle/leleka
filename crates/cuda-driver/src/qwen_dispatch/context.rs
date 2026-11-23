//! The Context side of qwen_dispatch: groups the fixed-kernel call families (GDN/PLE, GDN step, GR read chain,
//! MTP dense attention, MTP fixed kernels, QSA kernels) and re-uses the dispatch types of the parent.

use super::{
    Admission, Arguments, Asset, Backend, Context, DeviceBuffer, Error, FixedKernel, Operation, Result, admission,
    combine, execute, ffi, fixed_operands, owned_mtp_scratch, prepare_pair, qwen_ffi,
    ranges_layout, unload,
};
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
use super::prepare_gr_read_set;

mod context_gr_gate_mean_inject;
mod gdn_ple_fixed_kernels;
mod gdn_step_kernels;
mod gr_read_chain;
mod mtp_dense_attention;
mod mtp_fixed_kernels;
mod qsa_fixed_kernels;
