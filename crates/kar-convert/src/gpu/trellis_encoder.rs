//! The CUDA trellis encoder: blocks and the importance of each of their weights go up in batches, their 96 code bytes
//! and f16 scale come back.

use leleka_kar_codec::expert_file::BLOCK_WEIGHTS;
use leleka_kar_codec::trellis::{BLOCK_CODE_BYTES, encoder::BlockEncoder, value_table::state_values};

use super::driver::{Arg, Buffer, Gpu, Handle};

const PTX: &str = include_str!("../../kernels/trellis_encode.ptx");
const KERNEL: &str = "kar_trellis_encode";
/// One thread per trellis node.
const THREADS: [u32; 2] = [32, 16];
/// Blocks per launch: a fraction of a second of work, 64 MiB of weights.
pub const BATCH_BLOCKS: usize = 65536;

/// The device side of one launch.
struct Batch<'gpu> {
    weights: Buffer<'gpu>,
    importance: Buffer<'gpu>,
    values: Buffer<'gpu>,
    codes: Buffer<'gpu>,
    scales: Buffer<'gpu>,
}

pub struct TrellisEncoder<'gpu> {
    gpu: &'gpu Gpu,
    kernel: Handle,
    batch: Batch<'gpu>,
    code_rms: f32,
}

impl<'gpu> TrellisEncoder<'gpu> {
    pub fn new(gpu: &'gpu Gpu) -> Result<Self, String> {
        let kernel = gpu.kernel(PTX, KERNEL)?;
        let table = state_values();
        let batch = Batch {
            weights: gpu.buffer(BATCH_BLOCKS * BLOCK_WEIGHTS * 4)?,
            importance: gpu.buffer(BATCH_BLOCKS * BLOCK_WEIGHTS * 4)?,
            values: gpu.buffer(table.len())?,
            codes: gpu.buffer(BATCH_BLOCKS * BLOCK_CODE_BYTES)?,
            scales: gpu.buffer(BATCH_BLOCKS * 2)?,
        };
        batch.values.upload(&table)?;
        Ok(Self { gpu, kernel, batch, code_rms: BlockEncoder::new().code_root_mean_square() })
    }

    /// Encodes whole blocks of finite weights by the plain squared error.
    pub fn encode(&self, weights: &[f32], codes: &mut [u8], scales: &mut [u16]) -> Result<(), String> {
        let ones = vec![1.0f32; weights.len()];
        self.encode_weighted((weights, &ones), codes, scales)
    }

    /// Encodes whole blocks of finite weights into `codes` (96 bytes per block) and `scales`, minimising the squared
    /// error of every weight times its finite, non-negative importance.
    pub fn encode_weighted(
        &self,
        (weights, importance): (&[f32], &[f32]),
        codes: &mut [u8],
        scales: &mut [u16],
    ) -> Result<(), String> {
        let blocks = weights.len() / BLOCK_WEIGHTS;
        if !weights.len().is_multiple_of(BLOCK_WEIGHTS)
            || importance.len() != weights.len()
            || codes.len() != blocks * BLOCK_CODE_BYTES
            || scales.len() != blocks
        {
            return Err("trellis encode: the buffers do not hold the same number of whole blocks".into());
        }
        let size = BATCH_BLOCKS * BLOCK_WEIGHTS;
        let parts = weights.chunks(size).zip(importance.chunks(size));
        let outputs = codes.chunks_mut(BATCH_BLOCKS * BLOCK_CODE_BYTES).zip(scales.chunks_mut(BATCH_BLOCKS));
        for (input, (codes, scales)) in parts.zip(outputs) {
            self.encode_batch(input, codes, scales)?;
        }
        Ok(())
    }

    fn download(&self, codes: &mut [u8], scales: &mut [u16]) -> Result<(), String> {
        self.batch.codes.download(codes)?;
        let mut bytes = vec![0u8; scales.len() * 2];
        self.batch.scales.download(&mut bytes)?;
        for (scale, pair) in scales.iter_mut().zip(bytes.as_chunks::<2>().0) {
            *scale = u16::from_le_bytes([pair[0], pair[1]]);
        }
        Ok(())
    }

    fn encode_batch(
        &self,
        (weights, importance): (&[f32], &[f32]),
        codes: &mut [u8],
        scales: &mut [u16],
    ) -> Result<(), String> {
        self.batch.weights.upload(weights)?;
        self.batch.importance.upload(importance)?;
        let args = [
            Arg::Pointer(self.batch.weights.address),
            Arg::Pointer(self.batch.values.address),
            Arg::Pointer(self.batch.codes.address),
            Arg::Pointer(self.batch.scales.address),
            Arg::Float(self.code_rms),
            Arg::Pointer(self.batch.importance.address),
        ];
        self.gpu.run(self.kernel, scales.len() as u32, THREADS, &args)?;
        self.download(codes, scales)
    }
}
