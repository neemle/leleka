//! Model-free GPU proof that the GDN kernels of `prefill_stage.cu` (element-parallel dequantization; convolution, L2
//! norm and output norm with their guards folded in) produce the same bits and the same status words as the Original's
//! kernels they replace. Enable with `LELEKA_PREFILL_STAGE_GPU=yes` (needs a CUDA device; no model).
use super::*;
use crate::ple_batch_ffi::{BatchArg as A, KernelArguments, KernelModule};

#[path = "prefill_stage_gdn_gpu/rng.rs"]
mod rng;
use rng::download;
use rng::f32_bytes;
use rng::hd;
use rng::run_stage;
use rng::upload;
use rng::words;

#[path = "prefill_stage_gdn_gpu/enable_types.rs"]
mod enable_types;
use enable_types::ENABLE;
use enable_types::Old;
use enable_types::Rng;

#[path = "prefill_stage_gdn_gpu/gdn_recurrence_equals_the_original.rs"]
mod gdn_recurrence_equals_the_original;
#[path = "prefill_stage_gdn_gpu/gdn_stage_kernels_equal.rs"]
mod gdn_stage_kernels_equal;
#[path = "prefill_stage_gdn_gpu/gdn_tensor_core_scan_parity.rs"]
mod gdn_tensor_core_scan_parity;
