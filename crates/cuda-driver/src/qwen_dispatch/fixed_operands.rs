//! Operand groups of the closed fixed-ABI kernels of `Context`: the buffers that one kernel reads together or writes
//! together, so that a call names them by role instead of by position. The grouping never changes the kernel order.

use super::DeviceBuffer;

/// The fused GR weights of one MTP layer read: the RMS norm, the down and up projections and the injection
/// projection.
#[derive(Clone, Copy)]
pub struct MtpGrWeights<'a, 'b> {
    pub norm: &'a DeviceBuffer<'b>,
    pub down: &'a DeviceBuffer<'b>,
    pub up: &'a DeviceBuffer<'b>,
    pub inject: &'a DeviceBuffer<'b>,
}

/// What the GR down pass writes and the up pass reads: the low-rank rows, the per-stream RMS scales and the injection
/// scores.
pub struct MtpGrProducts<'a, 'b> {
    pub low_rank: &'a mut DeviceBuffer<'b>,
    pub rms_scales: &'a mut DeviceBuffer<'b>,
    pub injection_scores: &'a mut DeviceBuffer<'b>,
}

/// The residual streams of an MTP GR MLP read and the previous block's output and injection that are applied to them.
#[derive(Clone, Copy)]
pub struct MtpGrMlpResidual<'a, 'b> {
    pub streams: &'a DeviceBuffer<'b>,
    pub previous_block_output: &'a DeviceBuffer<'b>,
    pub previous_injection: &'a DeviceBuffer<'b>,
}

/// What the GR MLP up pass writes: the updated residual streams and the mixed row.
pub struct MtpGrMlpOutputs<'a, 'r, 'm> {
    pub residual_out: &'a mut DeviceBuffer<'r>,
    pub mixed: &'a mut DeviceBuffer<'m>,
}

/// The quantized expert weights of one S2 tile: the codes and their half scales.
#[derive(Clone, Copy)]
pub struct MtpS2TileWeights<'a, 'b> {
    pub codes: &'a DeviceBuffer<'b>,
    pub half_scales: &'a DeviceBuffer<'b>,
}

/// An activation row quantized to INT8: the values and their scales.
#[derive(Clone, Copy)]
pub struct MtpQuantizedInput<'a, 'b> {
    pub values: &'a DeviceBuffer<'b>,
    pub scales: &'a DeviceBuffer<'b>,
}

/// The expert `expert` of an Original 512-expert S2 bank.
#[derive(Clone, Copy)]
pub struct MtpS2SelectedExpert<'a, 'b> {
    pub bank: &'a DeviceBuffer<'b>,
    pub expert: u32,
}

/// The FP16 cell-major K and V rows of a dense MTP attention.
#[derive(Clone, Copy)]
pub struct MtpDenseKv<'a, 'b> {
    pub keys: &'a DeviceBuffer<'b>,
    pub values: &'a DeviceBuffer<'b>,
}

/// The attention position and the offset of the active window inside the K and V rings.
#[derive(Clone, Copy)]
pub struct MtpRingWindow {
    pub position: u32,
    pub offset: usize,
}

/// The inputs of a QSA index append: the raw key row, the key norm weight and the image before the append.
#[derive(Clone, Copy)]
pub struct QsaIndexAppendSource<'a, 'b> {
    pub raw: &'a DeviceBuffer<'b>,
    pub gamma: &'a DeviceBuffer<'b>,
    pub prior: &'a DeviceBuffer<'b>,
}

/// The pooled block keys of the QSA index and its spare (`dead`) rows.
#[derive(Clone, Copy)]
pub struct QsaPooledImage<'a, 'b> {
    pub pooled: &'a DeviceBuffer<'b>,
    pub dead: &'a DeviceBuffer<'b>,
}

/// The packed K and V cells a QSA attention reads (the output of `qsa_pack_kv`).
#[derive(Clone, Copy)]
pub struct QsaPackedKv<'a, 'b> {
    pub key: &'a DeviceBuffer<'b>,
    pub value: &'a DeviceBuffer<'b>,
}

/// What a PLE convolution step writes: the convolved row and the history for the next step.
pub struct PleConvResult<'a, 'o, 'h> {
    pub output: &'a mut DeviceBuffer<'o>,
    pub next_history: &'a mut DeviceBuffer<'h>,
}

/// What a GDN convolution step writes: the next history, the raw convolution and the SiLU-activated row.
pub struct GdnConvResult<'a, 'h, 'r, 'x> {
    pub next_history: &'a mut DeviceBuffer<'h>,
    pub raw: &'a mut DeviceBuffer<'r>,
    pub activated: &'a mut DeviceBuffer<'x>,
}

/// The Q, K and V rows of a GDN recurrence step.
#[derive(Clone, Copy)]
pub struct GdnQkv<'a, 'b> {
    pub q: &'a DeviceBuffer<'b>,
    pub k: &'a DeviceBuffer<'b>,
    pub v: &'a DeviceBuffer<'b>,
}

/// The gate and beta rows of a GDN recurrence step.
#[derive(Clone, Copy)]
pub struct GdnGates<'a, 'b> {
    pub gate: &'a DeviceBuffer<'b>,
    pub beta: &'a DeviceBuffer<'b>,
}

/// The completed producer rows a GDN step takes its Q, K and V ranges from: the normalized Q/K rows and the
/// SiLU-activated convolution row.
#[derive(Clone, Copy)]
pub struct GdnStepProducts<'a, 'b> {
    pub qk_normalized: &'a DeviceBuffer<'b>,
    pub conv_activated: &'a DeviceBuffer<'b>,
}

/// What a GDN recurrence step writes: the next state and the readout.
pub struct GdnStepResult<'a, 's, 'o> {
    pub next_state: &'a mut DeviceBuffer<'s>,
    pub output: &'a mut DeviceBuffer<'o>,
}

/// The readout and the gate `z` that the GDN output norm combines.
#[derive(Clone, Copy)]
pub struct GdnOutNormInput<'a, 'b> {
    pub readout: &'a DeviceBuffer<'b>,
    pub z: &'a DeviceBuffer<'b>,
}

/// The residual, the norm weight and the down and up projections of one fixed GR layer read.
#[derive(Clone, Copy)]
pub struct GrReadInputs<'a, 'b> {
    pub residual: &'a DeviceBuffer<'b>,
    pub gamma: &'a DeviceBuffer<'b>,
    pub down_weights: &'a DeviceBuffer<'b>,
    pub up_weights: &'a DeviceBuffer<'b>,
}

/// What the five GR read stages write: the normalized row, the down projection, its activation, the up gates, the
/// layer products and the mixed row.
pub struct GrReadOutputs<'a, 'b> {
    pub normalized: &'a mut DeviceBuffer<'b>,
    pub down: &'a mut DeviceBuffer<'b>,
    pub activated: &'a mut DeviceBuffer<'b>,
    pub gates: &'a mut DeviceBuffer<'b>,
    pub products: &'a mut DeviceBuffer<'b>,
    pub mixed: &'a mut DeviceBuffer<'b>,
}
