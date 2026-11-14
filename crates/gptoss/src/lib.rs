//! gpt-oss decoder on the Leleka CPU kernels. Decode runs one token at a time and prefill runs chunks of
//! tokens through the same code, so every weight row is read once per chunk. The KV cache is half precision.
//!
//! Weights stay in the (memory-mapped) model file as ggml blocks and are read in place; only the small
//! F32 tensors (norms, biases, router, sinks) are copied. Layer structure and constants follow
//! llama.cpp's gpt-oss graph (MIT, commit 3cf03257f219afbe7334045ff7c6a06ac68c627d): attention with
//! grouped KV heads, learned sinks, alternating sliding-window and full layers (even layers slide),
//! YaRN RoPE in NeoX pairing, a router with softmax over the selected logits, and experts that use a
//! clamped gated activation, with biases everywhere.
//!
//! Parallelism: a persistent pool ([`pool::Pool`]) runs each group of matrix-vector products as one
//! region; participants claim row chunks dynamically, so fast and slow cores share the work. A layer has
//! four regions (QKV, output projection, expert gate+up, expert down) instead of one per product.

pub mod ops;
pub mod pool;
pub mod sampling;
pub mod speculate;

use leleka_cpu_kernels::{Dispatch, MULTI_MAX, Q8rRef};
use leleka_gguf::{Gguf, TensorInfo, TensorType};
use pool::{ChunkCounter, Pool};
use std::fmt;
use std::sync::{Arc, RwLock};

const BLOCK: usize = 32;
const Q8_0_BYTES: usize = 34;
const MXFP4_BYTES: usize = 17;
/// Activation constants of the experts (llama.cpp's `swiglu_oai` defaults for gpt-oss).
pub const SWIGLU_ALPHA: f32 = 1.702;
pub const SWIGLU_LIMIT: f32 = 7.0;
/// Smallest chunk of rows a participant claims at once.
const MIN_CHUNK_ROWS: usize = 16;
/// Tokens per prefill chunk unless changed with [Model::set_prefill_chunk].
const DEFAULT_PREFILL_CHUNK: usize = 64;

#[cfg(test)]
mod tests;

mod bytes_and_errors;
pub use bytes_and_errors::{ModelBytes, ModelError};
mod config;
pub use config::Config;
mod weights;
use weights::{Bias, Layer, QMatrix};
pub use weights::{Kind, LayerView, WeightView};
mod tensor_loading;
use tensor_loading::{MatrixSpec, SharedBytes, f32_tensor, q_tensor};
mod quant_probes;
use quant_probes::{
    fake_bits_for, fake_quantize_q8_0, kar_expert_levels_for, kar_levels_for, kar_roundtrip_mxfp4, kar_roundtrip_q8_0,
};
mod model;
pub use model::Model;
mod profile;
pub use profile::Profile;
mod state_and_cache;
pub use state_and_cache::{LayerCache, PrefillAccelerator, PrefillJob, PrefillOffload, PrefillSpan, Reuse, State};
mod scalar_numerics;
use scalar_numerics::{argmax, dequantize_q8_0_row, f32_to_half_bits, half_to_f32};
mod parallel_jobs;
use parallel_jobs::{Act, AttentionParts, Chunk, ChunkResults, MatvecJob};
mod forward_attention;
mod forward_moe;
mod forward_pass;
mod generation;
mod parallel_region;
mod prefill;
mod settings;
