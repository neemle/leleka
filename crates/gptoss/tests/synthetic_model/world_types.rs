//! The dimensions and the plain types of the synthetic model.

#[allow(unused_imports)]
use super::*;

pub(super) struct Lcg(pub(super) u64);

// Tiny configuration.
pub(super) const BLOCKS: usize = 2;
pub(super) const E: usize = 64;
pub(super) const HEADS: usize = 4;
pub(super) const KV_HEADS: usize = 2;
pub(super) const HD: usize = 16;
pub(super) const NEXP: usize = 4;
pub(super) const USED: usize = 2;
pub(super) const FF: usize = 64;
pub(super) const WINDOW: usize = 3;
pub(super) const VOCAB: usize = 96;
pub(super) const BASE: f32 = 10000.0;
pub(super) const FACTOR: f32 = 4.0;
pub(super) const ORIG_CTX: u32 = 32;
pub(super) const EPS: f32 = 1e-5;
pub(super) const QW: usize = HEADS * HD;
pub(super) const KW: usize = KV_HEADS * HD;

pub(super) struct Tensor {
    pub(super) name: String,
    pub(super) dims: Vec<u64>,
    pub(super) code: u32,
    pub(super) bytes: Vec<u8>,
}

/// Dequantized (reference-side) copies of a layer's weights.
#[derive(Default)]
pub(super) struct RefLayer {
    pub(super) attn_norm: Vec<f32>,
    pub(super) wq: Vec<f32>,
    pub(super) wk: Vec<f32>,
    pub(super) wv: Vec<f32>,
    pub(super) wo: Vec<f32>,
    pub(super) bq: Vec<f32>,
    pub(super) bk: Vec<f32>,
    pub(super) bv: Vec<f32>,
    pub(super) bo: Vec<f32>,
    pub(super) sinks: Vec<f32>,
    pub(super) post_norm: Vec<f32>,
    pub(super) router_w: Vec<f32>,
    pub(super) router_b: Vec<f32>,
    pub(super) gate: Vec<f32>,
    pub(super) up: Vec<f32>,
    pub(super) down: Vec<f32>,
    pub(super) gate_b: Vec<f32>,
    pub(super) up_b: Vec<f32>,
    pub(super) down_b: Vec<f32>,
}

pub(super) struct World {
    pub(super) file: Vec<u8>,
    pub(super) embd: Vec<f32>,
    pub(super) output: Vec<f32>,
    pub(super) output_norm: Vec<f32>,
    pub(super) layers: Vec<RefLayer>,
}
