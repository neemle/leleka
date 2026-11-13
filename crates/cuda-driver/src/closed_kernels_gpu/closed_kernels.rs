//! Groups the submodules `closed_kernels_flash_and_s_gemv`, `closed_kernels_open_admit_run`.
//! Split out of `closed_kernels_gpu` to keep its files under the line limit.

#[allow(unused_imports)]
use super::*;

mod closed_kernels_flash_and_s_gemv;
mod closed_kernels_open_admit_run;
