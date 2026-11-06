//! End-to-end test on a tiny synthetic gpt-oss: random weights quantized by ggml's own reference
//! quantizers, run through the decoder, and compared with an INDEPENDENT f64 implementation written in
//! this file from the dequantized weights (closed-form RoPE, plain loops, no shared code with the
//! decoder). Activations are quantized to Q8_0 at the same points in both, using ggml's reference.
//!
//! This tests that the decoder implements the maths as specified in this repository's notes; whether
//! that maths equals the real model's is tested separately against the llama.cpp oracle.

use leleka_cpu_kernels::Dispatch;
use leleka_cpu_sys::oracle;
use leleka_gguf::Gguf;
use leleka_gptoss::{Model, State};

#[path = "synthetic_model/decoder_and_prefill.rs"]
mod decoder_and_prefill;
#[path = "synthetic_model/prefix_copy.rs"]
mod prefix_copy;
#[path = "synthetic_model/prefix_reuse_and_generation.rs"]
mod prefix_reuse_and_generation;

#[path = "synthetic_model/world_types.rs"]
mod world_types;
use world_types::{
    BASE, BLOCKS, E, EPS, FACTOR, FF, HD, HEADS, KV_HEADS, KW, Lcg, NEXP, ORIG_CTX, QW, RefLayer, Tensor, USED, VOCAB,
    WINDOW, World,
};
#[path = "synthetic_model/gguf_builder.rs"]
mod gguf_builder;
use gguf_builder::{build_gguf, f32t, mx, q8};
#[path = "synthetic_model/synthetic_world.rs"]
mod synthetic_world;
use synthetic_world::build_world;
#[path = "synthetic_model/reference_forward.rs"]
mod reference_forward;
use reference_forward::reference_logits;
#[path = "synthetic_model/decoder_runs.rs"]
mod decoder_runs;
use decoder_runs::{argmax, run_decoder};
