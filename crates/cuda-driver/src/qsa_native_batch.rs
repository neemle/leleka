//! Closed Original prompt K/V/Q and index projections; no decode substitution.
//! Registration/export and sealed assets are owned by Root integration.
use super::{Context, DeviceBuffer, Error, Result, combine, ffi};
use crate::NativeBatchWorkspace;
use crate::qsa_prompt_index::QsaWidths;
use crate::ple_batch_ffi::{BatchArg as A, KernelArguments, KernelModule};

const PTX: &[u8] = include_bytes!("qsa_native_batch.ptx");
// Root binds the exact pinned group32 native dequant asset after source integration.
const DEQUANT_PTX: Option<&[u8]> = Some(concat!(include_str!("offline_native_dequant_f16.ptx"), "\0").as_bytes());
const RESERVE: usize = 128 * 1024 * 1024;
/// The Flash-Next workspace at capacity 64; other models size theirs with
/// `QsaNativeBatchWorkspace::prompt_device_bytes`.
pub const QSA_NATIVE_BATCH_BYTES: usize = 67108864 + 64 * (6144 * 4 * 2 + 6144 * 2 + 2560 * 2 * 2 + 12288 * 4) + 12;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QsaNativeKind {
    Q4K,
    Q5K,
    Q6K,
    Iq4Xs,
    Q8_0,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QsaNativePacking {
    HighOnly,
    HighAndLow,
}
pub struct QsaNativeProjections {
    pub k: Box<[f32]>,
    pub v: Box<[f32]>,
    pub q: Box<[f32]>,
    pub index_k: Box<[f32]>,
    pub index_q: Box<[f32]>,
}
/// The five input-projection weights (K, V, Q, index-K, index-Q) and the quantization of the first three.
pub struct QsaInputWeights<'a, 'b> {
    pub weights: [&'a DeviceBuffer<'b>; 5],
    /// `None` is a BF16 matrix.
    pub kinds: [Option<QsaNativeKind>; 3],
}
/// The Out projection input: the attended rows and their gates, `t * heads * head_dim` values each.
pub struct QsaGatedAttention<'a> {
    pub attended: &'a [f32],
    pub gates: &'a [f32],
}
/// The Out weight buffer and its quantization. The gated attention rows reach the Out GEMM as FP16, so a BF16 Out
/// matrix has no kernel (it would need a BF16-output variant of `qsa_prompt_device_gate`) and is not representable.
pub struct QsaNativeWeight<'a, 'b> {
    pub buffer: &'a DeviceBuffer<'b>,
    pub kind: QsaNativeKind,
}
pub struct QsaNativeBatchWorkspace<'ctx> {
    capacity: usize,
    widths: QsaWidths,
    sizes: [usize; 8],
    context: &'ctx Context<'ctx>,
    buffers: [Option<DeviceBuffer<'ctx>>; 8],
    packing: QsaNativePacking,
    module: Option<KernelModule>,
    dequant: Option<KernelModule>,
    scalars: Box<[f32; 3]>,
    failed: bool,
}

mod batch_sizes;
mod qsa_native_kind;
mod native_projections;
pub(crate) use qsa_native_kind::QSA_DEQUANT_ENTRIES;
