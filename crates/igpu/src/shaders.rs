//! WGSL source for the matrix-product kernels, generated as text.
//!
//! The generator writes every accumulator and operand as a named scalar. That is not style: a first version
//! with dynamically indexed private arrays ran 4-6 times slower because the driver spilled them to scratch
//! memory (see `experiments/igpu-spike`).

use crate::WeightKind;

mod gemm;
mod gemm_template;
#[allow(unused_imports)]
pub use gemm::*;

mod tiling_norm_and_rope;
pub use tiling_norm_and_rope::{RMSNORM_QUANT, ROPE, TILE_M, TILE_N};
mod kv_store;
pub use kv_store::KV_STORE;
mod attention;
pub use attention::ATTENTION;
mod quantize_and_swiglu;
pub use quantize_and_swiglu::{QUANTIZE, SWIGLU_QUANT};
mod routing_and_combine;
pub use routing_and_combine::{MOE_COMBINE, ROUTER};
mod f16_round;
use f16_round::F16_ROUND;
