//! Command list primitives of the PLE batch queue: how a recorded Kernel or Gemm command is launched, helpers that
//! append kernel and finite-scan commands, host staging/decode of f32 buffers, and the queue Drop (best-effort close).

use super::{A, Blas, BufferHandle, Command, Error, KernelArguments, KernelModule, PleBatchQueue, Result};
use crate::ple_batch_ffi::{GemmDims, GemmOperands, GemmScalars, LinearLaunch};

impl Drop for PleBatchQueue<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
impl Command {
    pub(super) fn launch(&mut self, blas: &Blas, pack: &KernelModule, module: &KernelModule) -> Result<()> {
        match self {
            Self::Kernel { index, grid, block, args } => {
                if *index == 0 {
                    pack.launch(0, LinearLaunch::new(*grid, *block, blas.stream()), args)
                } else {
                    module.launch(*index - 1, LinearLaunch::new(*grid, *block, blas.stream()), args)
                }
            }
            Self::Gemm { input, weight, output, rows, n, alpha, beta } => {
                let operands = GemmOperands { x: *input, w: *weight, y: *output };
                blas.gemm_bf16(
                    operands,
                    GemmDims { tokens: *rows, outputs: *n, depth: 2560 },
                    GemmScalars { alpha, beta },
                )
            }
        }
    }
}
pub(super) fn push(commands: &mut Vec<Command>, index: usize, grid: u32, block: u32, args: Vec<A>) {
    commands.push(Command::Kernel { index, grid, block, args: Box::new(KernelArguments::new(args)) });
}
/// The tensor a finite scan covers: `words` values per row over `rows` rows.
#[derive(Clone, Copy)]
pub(super) struct ScanExtent {
    words: i32,
    rows: i32,
}
impl ScanExtent {
    /// A scan over `rows` rows of `words` values.
    pub(super) const fn new(words: i32, rows: i32) -> Self {
        Self { words, rows }
    }
}
pub(super) fn scan(
    commands: &mut Vec<Command>,
    data: BufferHandle,
    status: BufferHandle,
    extent: ScanExtent,
    role: i32,
) {
    let ScanExtent { words, rows } = extent;
    push(
        commands,
        7,
        (words as u32 * rows as u32).div_ceil(256),
        256,
        vec![A::Address(data), A::Address(status), A::I32(words), A::I32(rows), A::I32(role)],
    );
}
pub(super) fn staging(count: usize) -> Result<Vec<u8>> {
    let mut v = Vec::new();
    v.try_reserve_exact(count).map_err(|_| Error::HostAllocation)?;
    v.resize(count, 0);
    Ok(v)
}
pub(super) fn float_staging(values: &[f32]) -> Result<Vec<u8>> {
    let mut v = staging(values.len().checked_mul(4).ok_or(Error::HostAllocation)?)?;
    for (x, b) in values.iter().zip(v.as_chunks_mut::<4>().0) {
        b.copy_from_slice(&x.to_le_bytes());
    }
    Ok(v)
}
pub(super) fn float_owner(words: usize) -> Result<Vec<f32>> {
    let mut v = Vec::new();
    v.try_reserve_exact(words).map_err(|_| Error::HostAllocation)?;
    v.resize(words, 0.0);
    Ok(v)
}
pub(super) fn decode(bytes: &[u8], values: &mut [f32]) {
    for (x, b) in values.iter_mut().zip(bytes.as_chunks::<4>().0) {
        *x = f32::from_le_bytes(*b);
    }
}
