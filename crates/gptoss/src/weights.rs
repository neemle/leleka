//! The quantized weight matrices, biases and per-layer views of the loaded model.

use super::{Arc, BLOCK, MXFP4_BYTES, ModelBytes, Q8_0_BYTES};

/// Block format of a weight matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Q8_0,
    Mxfp4,
}

/// A read-only view of a row-major quantized matrix in ggml blocks (`rows` rows of `cols` columns).
#[derive(Clone, Copy, Debug)]
pub struct WeightView<'a> {
    pub kind: Kind,
    pub rows: usize,
    pub cols: usize,
    pub data: &'a [u8],
}

impl<'a> From<&'a QMatrix> for WeightView<'a> {
    fn from(m: &'a QMatrix) -> Self {
        Self {
            kind: m.kind,
            rows: m.rows,
            cols: m.cols,
            data: m.data(),
        }
    }
}

/// Read-only access to the weights of one layer, for prefill accelerators. The expert matrices hold
/// `n_expert * n_ff` (gate, up) or `n_expert * n_embd` (down) rows, expert after expert; their biases are laid
/// out the same way.
pub struct LayerView<'a> {
    pub attn_norm: &'a [f32],
    pub wq: WeightView<'a>,
    pub wk: WeightView<'a>,
    pub wv: WeightView<'a>,
    pub wo: WeightView<'a>,
    pub bq: &'a [f32],
    pub bk: &'a [f32],
    pub bv: &'a [f32],
    pub bo: &'a [f32],
    pub sinks: &'a [f32],
    pub post_norm: &'a [f32],
    pub router_w: &'a [f32],
    pub router_b: &'a [f32],
    pub gate: WeightView<'a>,
    pub up: WeightView<'a>,
    pub down: WeightView<'a>,
    pub gate_b: &'a [f32],
    pub up_b: &'a [f32],
    pub down_b: &'a [f32],
}

/// A row-major quantized matrix viewed in place in the shared model bytes.
#[derive(Clone)]
pub(super) struct QMatrix {
    pub(super) bytes: Arc<dyn ModelBytes>,
    pub(super) offset: usize,
    pub(super) len: usize,
    pub(super) rows: usize,
    pub(super) cols: usize,
    pub(super) kind: Kind,
}

impl QMatrix {
    pub(super) fn block_bytes(&self) -> usize {
        match self.kind {
            Kind::Q8_0 => Q8_0_BYTES,
            Kind::Mxfp4 => MXFP4_BYTES,
        }
    }

    pub(super) fn row_bytes(&self) -> usize {
        self.cols / BLOCK * self.block_bytes()
    }

    pub(super) fn data(&self) -> &[u8] {
        &self.bytes.bytes()[self.offset..self.offset + self.len]
    }
}

/// A bias vector shared between jobs, with the offset of the slice that belongs to one product.
#[derive(Clone)]
pub(super) struct Bias {
    pub(super) data: Arc<Vec<f32>>,
    pub(super) offset: usize,
}

pub(super) struct Layer {
    pub(super) attn_norm: Vec<f32>,
    pub(super) wq: QMatrix,
    pub(super) wk: QMatrix,
    pub(super) wv: QMatrix,
    pub(super) wo: QMatrix,
    pub(super) bq: Arc<Vec<f32>>,
    pub(super) bk: Arc<Vec<f32>>,
    pub(super) bv: Arc<Vec<f32>>,
    pub(super) bo: Arc<Vec<f32>>,
    pub(super) sinks: Arc<Vec<f32>>,
    pub(super) post_norm: Vec<f32>,
    pub(super) router_w: Vec<f32>,
    pub(super) router_b: Vec<f32>,
    pub(super) gate: QMatrix,
    pub(super) up: QMatrix,
    pub(super) down: QMatrix,
    pub(super) gate_b: Arc<Vec<f32>>,
    pub(super) up_b: Arc<Vec<f32>>,
    pub(super) down_b: Arc<Vec<f32>>,
}
