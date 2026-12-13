//! One expert matrix from the planes of its stage files to Q8_0 bytes.

use super::{ExpertStageCodec, trellis_block};
use leleka_kar_codec::f32_to_f16_bits;
use leleka_quant_core::f16_bits_to_f32;

pub(super) const BLOCK_WEIGHTS: usize = trellis_block::BLOCK_WEIGHTS;
const Q8_WEIGHTS: usize = 32;
pub(super) const Q8_BYTES: usize = 34;
const Q8_PER_BLOCK: usize = BLOCK_WEIGHTS / Q8_WEIGHTS;
const SCALE_BYTES: usize = 2;

impl ExpertStageCodec {
    fn code_bytes(self) -> usize {
        match self {
            Self::Int8 => BLOCK_WEIGHTS,
            Self::Trellis => trellis_block::CODE_BYTES,
        }
    }

    /// Bytes of one expert of `blocks` blocks in a stage file.
    pub(super) fn expert_bytes(self, blocks: usize) -> usize {
        blocks * (self.code_bytes() + SCALE_BYTES)
    }
}

/// Bytes of one expert of `blocks` blocks of 256 weights in the served form.
pub(super) fn served_bytes(blocks: usize) -> usize {
    blocks * Q8_PER_BLOCK * Q8_BYTES
}

/// Squared error and squared norm of the re-quantisation of summed stages.
#[derive(Clone, Copy, Default)]
pub(super) struct Residual {
    pub(super) error: f64,
    pub(super) norm: f64,
}

/// One block of one stage: the int8 values and the f16 scale bits.
struct StageBlock {
    values: [i8; BLOCK_WEIGHTS],
    scale: u16,
}

fn stage_block(
    codec: ExpertStageCodec,
    expert: &[u8],
    (block, blocks): (usize, usize),
    levels: &[i8; 256],
) -> StageBlock {
    let width = codec.code_bytes();
    let code = &expert[block * width..][..width];
    let at = blocks * width + block * SCALE_BYTES;
    let scale = u16::from_le_bytes([expert[at], expert[at + 1]]);
    let mut values = [0i8; BLOCK_WEIGHTS];
    match codec {
        ExpertStageCodec::Int8 => values.iter_mut().zip(code).for_each(|(v, &byte)| *v = byte as i8),
        ExpertStageCodec::Trellis => trellis_block::decode(code, levels, &mut values),
    }
    StageBlock { values, scale }
}

/// One stage: its int8 values and scale are stored as they are, the scale repeated over the eight Q8_0 blocks.
fn copy_stage(source: &StageBlock, out: &mut [u8]) {
    for (part, q8) in out.as_chunks_mut::<Q8_BYTES>().0.iter_mut().enumerate() {
        q8[..SCALE_BYTES].copy_from_slice(&source.scale.to_le_bytes());
        for (byte, value) in q8[SCALE_BYTES..].iter_mut().zip(&source.values[part * Q8_WEIGHTS..]) {
            *byte = *value as u8;
        }
    }
}

/// Several stages: the weights are summed and each block of 32 gets its own scale.
fn requantise(sum: &[f32; BLOCK_WEIGHTS], out: &mut [u8], residual: &mut Residual) {
    for (weights, q8) in sum.as_chunks::<Q8_WEIGHTS>().0.iter().zip(out.as_chunks_mut::<Q8_BYTES>().0) {
        let largest = weights.iter().fold(0.0f32, |m, w| m.max(w.abs()));
        let bits = f32_to_f16_bits(largest / 127.0);
        let scale = f16_bits_to_f32(bits);
        q8[..SCALE_BYTES].copy_from_slice(&bits.to_le_bytes());
        for (byte, &weight) in q8[SCALE_BYTES..].iter_mut().zip(weights) {
            let value = if scale > 0.0 { (weight / scale).round().clamp(-127.0, 127.0) } else { 0.0 };
            *byte = (value as i8) as u8;
            residual.error += f64::from(weight - value * scale).powi(2);
            residual.norm += f64::from(weight).powi(2);
        }
    }
}

/// Converts one expert: `stages` holds the codec and the expert's bytes of every stage file.
pub(super) fn convert(
    stages: &[(ExpertStageCodec, Vec<u8>)],
    blocks: usize,
    levels: &[i8; 256],
    out: &mut [u8],
    residual: &mut Residual,
) {
    for (block, q8) in out.as_chunks_mut::<{ Q8_PER_BLOCK * Q8_BYTES }>().0.iter_mut().enumerate().take(blocks) {
        if let [(codec, expert)] = stages {
            copy_stage(&stage_block(*codec, expert, (block, blocks), levels), q8);
            continue;
        }
        let mut sum = [0.0f32; BLOCK_WEIGHTS];
        for (codec, expert) in stages {
            let source = stage_block(*codec, expert, (block, blocks), levels);
            let scale = f16_bits_to_f32(source.scale);
            sum.iter_mut().zip(source.values).for_each(|(w, v)| *w += f32::from(v) * scale);
        }
        requantise(&sum, q8, residual);
    }
}
