//! All blocks of one matrix family in one arm: the code bytes and the scales in weight order, their decoded values
//! and their file layout (per expert the code plane, then the scale plane).

use leleka_kar_codec::expert_file::{Arm, BLOCK_WEIGHTS, SCALE_BYTES};
use leleka_kar_codec::int8_reference;
use leleka_kar_codec::trellis::decoder;

use crate::gpu::trellis_encoder::TrellisEncoder;
use crate::parallel::zip_chunks;

pub struct Planes {
    arm: Arm,
    codes: Vec<u8>,
    scales: Vec<u16>,
}

impl Planes {
    /// The reference arm, on the processor.
    pub fn reference(weights: &[f32]) -> Self {
        let record = BLOCK_WEIGHTS + SCALE_BYTES;
        let blocks = weights.len() / BLOCK_WEIGHTS;
        let mut records = vec![0u8; blocks * record];
        zip_chunks((weights, BLOCK_WEIGHTS), (&mut records, record), |_, weights, record| {
            let (codes, scale) = record.split_at_mut(BLOCK_WEIGHTS);
            scale.copy_from_slice(&int8_reference::encode_block(weights, codes).to_le_bytes());
        });
        let codes = records.chunks_exact(record).flat_map(|r| &r[..BLOCK_WEIGHTS]).copied().collect();
        let scale_of = |r: &[u8]| u16::from_le_bytes([r[BLOCK_WEIGHTS], r[BLOCK_WEIGHTS + 1]]);
        let scales = records.chunks_exact(record).map(scale_of).collect();
        Self { arm: Arm::Reference, codes, scales }
    }

    /// A trellis arm, on the GPU.
    pub fn trellis(encoder: &TrellisEncoder<'_>, arm: Arm, weights: &[f32]) -> Result<Self, String> {
        let blocks = weights.len() / BLOCK_WEIGHTS;
        let mut codes = vec![0u8; blocks * arm.block_code_bytes()];
        let mut scales = vec![0u16; blocks];
        encoder.encode(weights, &mut codes, &mut scales)?;
        Ok(Self { arm, codes, scales })
    }

    /// A trellis arm that counts every weight's squared error `importance` times, on the GPU.
    pub fn weighted(
        encoder: &TrellisEncoder<'_>,
        arm: Arm,
        weights: &[f32],
        importance: &[f32],
    ) -> Result<Self, String> {
        let blocks = weights.len() / BLOCK_WEIGHTS;
        let mut codes = vec![0u8; blocks * arm.block_code_bytes()];
        let mut scales = vec![0u16; blocks];
        encoder.encode_weighted((weights, importance), &mut codes, &mut scales)?;
        Ok(Self { arm, codes, scales })
    }

    /// Code bytes and scales already made, in weight order.
    pub fn from_blocks(arm: Arm, codes: Vec<u8>, scales: Vec<u16>) -> Self {
        Self { arm, codes, scales }
    }

    /// The planes of a file of experts of `blocks_per_expert` blocks.
    pub fn from_file(arm: Arm, file: &[u8], blocks_per_expert: usize) -> Result<Self, String> {
        let code_plane = blocks_per_expert * arm.block_code_bytes();
        let expert = code_plane + blocks_per_expert * SCALE_BYTES;
        if file.is_empty() || file.len() % expert != 0 {
            return Err("a file that does not hold whole experts".into());
        }
        let (mut codes, mut scales) = (Vec::new(), Vec::new());
        for one in file.chunks_exact(expert) {
            codes.extend_from_slice(&one[..code_plane]);
            scales.extend(one[code_plane..].as_chunks::<2>().0.iter().map(|pair| u16::from_le_bytes(*pair)));
        }
        Ok(Self { arm, codes, scales })
    }

    pub fn arm(&self) -> Arm {
        self.arm
    }

    pub fn codes(&self) -> &[u8] {
        &self.codes
    }

    pub fn scales(&self) -> &[u16] {
        &self.scales
    }

    /// The weights the arm's own bytes stand for. `state_values` is the trellis code's table.
    pub fn values(&self, state_values: &[i8]) -> Vec<f32> {
        let mut out = vec![0.0f32; self.scales.len() * BLOCK_WEIGHTS];
        let code_bytes = self.arm.block_code_bytes();
        zip_chunks((&self.codes, code_bytes), (&mut out, BLOCK_WEIGHTS), |block, codes, weights| {
            let scale = self.scales[block];
            match self.arm {
                Arm::Reference => int8_reference::decode_block(codes, scale, weights),
                _ => decoder::decode_block(state_values, codes, scale, weights),
            }
        });
        out
    }

    /// The file: experts of `blocks_per_expert` blocks in order.
    pub fn file_bytes(&self, blocks_per_expert: usize) -> Vec<u8> {
        let code_plane = blocks_per_expert * self.arm.block_code_bytes();
        let mut out = Vec::with_capacity(self.codes.len() + self.scales.len() * SCALE_BYTES);
        let experts = self.codes.chunks_exact(code_plane).zip(self.scales.chunks_exact(blocks_per_expert));
        for (codes, scales) in experts {
            out.extend_from_slice(codes);
            scales.iter().for_each(|scale| out.extend_from_slice(&scale.to_le_bytes()));
        }
        out
    }
}
