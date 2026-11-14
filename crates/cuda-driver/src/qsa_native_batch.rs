//! Closed Original prompt K/V/Q and index projections; no decode substitution.
//! Registration/export and sealed assets are owned by Root integration.
use super::{Context, DeviceBuffer, Error, Result, combine, ffi};
use crate::NativeBatchWorkspace;
use crate::ple_batch_ffi::{BatchArg as A, KernelArguments, KernelModule};

const PTX: &[u8] = include_bytes!("qsa_native_batch.ptx");
// Root binds the exact pinned group32 native dequant asset after source integration.
const DEQUANT_PTX: Option<&[u8]> = Some(concat!(include_str!("offline_native_dequant_f16.ptx"), "\0").as_bytes());
const RESERVE: usize = 128 * 1024 * 1024;
const SIZES: [usize; 8] =
    [67108864, 64 * 6144 * 4, 64 * 6144 * 4, 64 * 6144 * 2, 64 * 2560 * 2, 64 * 2560 * 2, 64 * 12288 * 4, 12];
pub const QSA_NATIVE_BATCH_BYTES: usize = 67108864 + 64 * (6144 * 4 * 2 + 6144 * 2 + 2560 * 2 * 2 + 12288 * 4) + 12;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QsaNativeKind {
    Q4K,
    Q5K,
    Q6K,
    Iq4Xs,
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
    pub kinds: [QsaNativeKind; 3],
}
/// The Out projection input: the attended rows and their gates, `t * 6144` values each.
pub struct QsaGatedAttention<'a> {
    pub attended: &'a [f32],
    pub gates: &'a [f32],
}
/// A weight buffer and its quantization.
pub struct QsaNativeWeight<'a, 'b> {
    pub buffer: &'a DeviceBuffer<'b>,
    pub kind: QsaNativeKind,
}
pub struct QsaNativeBatchWorkspace<'ctx> {
    capacity: usize,
    sizes: [usize; 8],
    context: &'ctx Context<'ctx>,
    buffers: [Option<DeviceBuffer<'ctx>>; 8],
    packing: QsaNativePacking,
    module: Option<KernelModule>,
    dequant: Option<KernelModule>,
    scalars: Box<[f32; 3]>,
    failed: bool,
}

mod qsa_native_kind;
#[allow(unused_imports)]
use qsa_native_kind::encoded;
mod native_projections;
