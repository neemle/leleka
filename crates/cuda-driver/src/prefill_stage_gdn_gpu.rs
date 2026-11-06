//! Model-free GPU proof that the GDN kernels of `prefill_stage.cu` (element-parallel dequantization; convolution, L2
//! norm and output norm with their guards folded in) produce the same bits and the same status words as the Original's
//! kernels they replace. Enable with `LELEKA_PREFILL_STAGE_GPU=yes` (needs a CUDA device; no model).
use super::*;
use crate::ple_batch_ffi::{BatchArg as A, KernelArguments, KernelModule};

#[path = "prefill_stage_gdn_gpu/impl_rng.rs"]
mod impl_rng;
#[allow(unused_imports)]
use impl_rng::download;
#[allow(unused_imports)]
use impl_rng::f32_bytes;
#[allow(unused_imports)]
use impl_rng::hd;
#[allow(unused_imports)]
use impl_rng::run_stage;
#[allow(unused_imports)]
use impl_rng::upload;
#[allow(unused_imports)]
use impl_rng::words;

#[path = "prefill_stage_gdn_gpu/enable_types.rs"]
mod enable_types;
#[allow(unused_imports)]
use enable_types::ENABLE;
#[allow(unused_imports)]
use enable_types::Old;
#[allow(unused_imports)]
use enable_types::Rng;

#[path = "prefill_stage_gdn_gpu/gdn_recurrence_equals_the_original.rs"]
mod gdn_recurrence_equals_the_original;
#[path = "prefill_stage_gdn_gpu/gdn_stage_kernels_equal.rs"]
mod gdn_stage_kernels_equal;
