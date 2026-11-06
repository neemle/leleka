//! Moved out of the parent module by STRA-338: MATVEC_EXECUTION_FAILURES, MATVEC_POISON, MATVEC_ERRORS, MatvecFixture.

#[allow(unused_imports)]
use super::*;

pub(super) const MATVEC_EXECUTION_FAILURES: &[&str] = &[
    "matvec_load",
    "matvec_lookup",
    "matvec_null_load",
    "matvec_null_function",
    "matvec_launch",
    "matvec_sync",
    "matvec_launch_sync",
    "matvec_launch_sync_pop",
    "matvec_pop",
    "matvec_wrong_pop",
    "matvec_lookup_unload",
    "matvec_push",
];
pub(super) const MATVEC_POISON: &[&str] = &[
    "matvec_sync",
    "matvec_launch_sync",
    "matvec_launch_sync_pop",
    "matvec_pop",
    "matvec_wrong_pop",
    "matvec_lookup_unload",
];
pub(super) const MATVEC_ERRORS: &[(&str, &[&str])] = &[
    ("matvec_load", &["cuModuleLoadData"]),
    ("matvec_lookup", &["cuModuleGetFunction"]),
    ("matvec_lookup_unload", &["cuModuleGetFunction", "cuModuleUnload"]),
    ("matvec_launch", &["cuLaunchKernel"]),
    ("matvec_sync", &["cuCtxSynchronize"]),
    ("matvec_launch_sync", &["cuLaunchKernel", "cuCtxSynchronize"]),
    ("matvec_launch_sync_pop", &["cuLaunchKernel", "cuCtxSynchronize", "cuCtxPopCurrent_v2"]),
    ("matvec_pop", &["cuCtxPopCurrent_v2"]),
    ("matvec_push", &["cuCtxPushCurrent_v2"]),
];
pub(super) struct MatvecFixture<'a> {
    pub(super) context: &'a leleka_cuda_driver::Context<'a>,
    pub(super) case: &'a str,
    pub(super) a: leleka_cuda_driver::DeviceBuffer<'a>,
    pub(super) b: leleka_cuda_driver::DeviceBuffer<'a>,
    pub(super) out: leleka_cuda_driver::DeviceBuffer<'a>,
    pub(super) matrix: Vec<f32>,
    pub(super) vector: Vec<f32>,
    pub(super) rows: usize,
    pub(super) columns: usize,
}
