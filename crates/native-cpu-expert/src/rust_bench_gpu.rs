//! Required genuine CUDA binding for the Original parity executable.
//! No implementation here invents device results or treats a host oracle as GPU.
use crate::rust_ggml::{Kind, NativeFormat};

/// Implementations own one actual CUDA stream. Expert handles own all Original
/// blob/input/Q8/scratch/output/pointer/start/count/destination/token buffers.
/// Each completed download must synchronize that stream before releasing any
/// source/destination or returning values. Failure drains/releases exhaustively
/// preserving the first error; uncertain completion retains and poisons owners.
pub trait ParityGpu {
    type Expert;
    fn prepare_expert(&mut self, format: &NativeFormat, blob: &[u8], input: &[f32]) -> Result<Self::Expert, String>;
    /// Enqueue the actual grouped kernel. `download_expert` performs its drain.
    fn enqueue_expert(&mut self, expert: &mut Self::Expert) -> Result<(), String>;
    fn download_expert(&mut self, expert: &mut Self::Expert) -> Result<Vec<f32>, String>;
    fn old_kernels(&self) -> bool;
    fn set_old_kernels(&mut self, old: bool);
    /// On the SAME actual blob owner, call Original F32/F16 dequantizers,
    /// synchronize, then download both complete products, in that order.
    fn dequantize_expert_role(&mut self, expert: &Self::Expert, role: usize) -> Result<(Vec<f32>, Vec<u16>), String>;
    fn embed_expert_gate(&mut self, expert: &Self::Expert, rows: &[i32]) -> Result<Vec<f32>, String>;
    fn release_expert(&mut self, expert: Self::Expert) -> Result<(), String>;
    /// Original quant_q8_1 -> iq_mmvq(7), one drain, downloads output THEN
    /// actual 20*36 Q8_1 bytes, releases all four real buffers.
    fn q5_one_min(&mut self, weights: &[u8], input: &[f32]) -> Result<(Vec<f32>, Vec<u8>), String>;
    fn embed_type_supported(&self, kind: i32) -> bool;
    fn iq_supported(&self, kind: i32) -> bool;
    fn row_bytes(&self, kind: i32, width: usize) -> usize;
    /// Original BF16 gather then full F32 dequant, each drained and downloaded
    /// separately, on the same actual table/output owners. Infinities are valid.
    fn bf16_embedding(&mut self, table: &[u16], ids: &[i32]) -> Result<(Vec<f32>, Vec<f32>), String>;
    fn close(self) -> Result<(), String>;
}

/// Literal native_expert_supported geometry from iq_kernels.cu; this is kernel
/// dispatch metadata, never evidence that a device operation completed.
pub fn expert_supported(gu: Kind, down: Kind, h: usize, ff: usize) -> bool {
    let g = gu.original_id();
    let d = down.original_id();
    let gu_ok = matches!(g, 16 | 17 | 18 | 21 | 22 | 23 | 29 | 42 | 12 | 13 | 8);
    let down_ok = matches!(d, 20 | 23 | 42 | 7 | 8);
    let is_iq = |t| matches!(t, 16 | 17 | 18 | 20 | 21 | 22 | 23 | 29 | 42 | 11 | 12 | 13 | 7 | 8);
    gu_ok
        && down_ok
        && is_iq(g)
        && is_iq(d)
        && h % gu.block().0 == 0
        && ff % down.block().0 == 0
        && h % 256 == 0
        && ff.checked_mul(h).is_some_and(|n| n % 256 == 0)
}
