//! WGSL source for the matrix-product kernels, generated as text.
//!
//! The generator writes every accumulator and operand as a named scalar. That is not style: a first version
//! with dynamically indexed private arrays ran 4-6 times slower because the driver spilled them to scratch
//! memory (see `experiments/igpu-spike`).

use crate::WeightKind;

mod gemm;
mod gemm_template;
pub use gemm::*;

mod rmsnorm_rope_shaders;
pub use rmsnorm_rope_shaders::{RMSNORM_QUANT, ROPE, TILE_M, TILE_N};
mod kv_store;
pub use kv_store::KV_STORE;
mod attention;
pub use attention::ATTENTION;
mod quantize_shaders;
pub use quantize_shaders::{QUANTIZE, SWIGLU_QUANT};
mod expert_routing_shaders;
pub use expert_routing_shaders::{MOE_COMBINE, ROUTER};
mod f16_round;
use f16_round::F16_ROUND;
