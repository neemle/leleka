//! Model-free GPU proof that the GR kernels with their guards folded in (`leleka_prefill_gr_*`) equal the original
//! kernels followed by the separate guard kernels: identical outputs and identical flag words, on clean data and with a
//! non-finite R word, a non-finite gate word and an overflowing product. Enable with `LELEKA_PREFILL_STAGE_GPU=yes`.
use super::*;
use crate::ple_batch_ffi::{BatchArg as A, KernelArguments, KernelModule};

#[path = "prefill_stage_gr_gpu/rng.rs"]
mod rng;
#[allow(unused_imports)]
use rng::download;
#[allow(unused_imports)]
use rng::f32_bytes;
#[allow(unused_imports)]
use rng::h;
#[allow(unused_imports)]
use rng::run_all;
#[allow(unused_imports)]
use rng::upload;

#[path = "prefill_stage_gr_gpu/enable_types.rs"]
mod enable_types;
#[allow(unused_imports)]
use enable_types::ENABLE;
#[allow(unused_imports)]
use enable_types::Launch;
#[allow(unused_imports)]
use enable_types::Rng;

#[path = "prefill_stage_gr_gpu/gr_fused_guards_equal.rs"]
mod gr_fused_guards_equal;
#[path = "prefill_stage_gr_gpu/gr_kernels_run_near_their.rs"]
mod gr_kernels_run_near_their;
