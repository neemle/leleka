//! Literal Original BF16/cuBLAS PLE projection plus causal native postops.
//! Actual row products carry transport/finite evidence only, never a PleOwner,
//! binding, token, position, journal or session capability.
use crate::ple_batch_ffi::{BatchArg as A, Blas, KernelArguments, KernelModule};
use crate::{
    Context, DeviceBuffer, Error, NativeBatchWorkspace, PleClosedRefusal, PleClosedWeights, Result, combine,
    ffi::BufferHandle,
};
use std::ffi::CStr;

const SIZES: [usize; 15] = [
    655360, 2621440, 368640, 2621440, 655360, 2621440, 2621440, 1024, 2621440, 2621440, 2621440, 23592960, 327680,
    327680, 2560,
];
pub const PLE_BATCH_QUEUE_BYTES: usize = 44_281_344;
const RESERVE: usize = 128 * 1024 * 1024;
const REFUSALS: [PleClosedRefusal; 10] = [
    PleClosedRefusal::Key,
    PleClosedRefusal::Value,
    PleClosedRefusal::KeyNorm,
    PleClosedRefusal::QueryNorm,
    PleClosedRefusal::Gate,
    PleClosedRefusal::Gated,
    PleClosedRefusal::Normalized,
    PleClosedRefusal::Conv,
    PleClosedRefusal::History,
    PleClosedRefusal::Streams,
];
const ENTRIES: [&CStr; 7] =
    [c"ple_rms", c"ple_gate", c"ple_broadcast", c"ple_conv", c"ple_history", c"ple_snapshots", c"ple_finite"];
// Root must replace BOTH with an actual compiled asset+SHA after source intake.
// The placeholder never becomes a runnable success stand-in.
const PACK_ENTRIES: [&CStr; 1] = [c"ple_pack"];
const PTX_SHA256: Option<[u8; 32]> = Some([
    95, 165, 201, 48, 244, 12, 180, 157, 158, 121, 163, 94, 25, 17, 198, 133, 129, 249, 44, 9, 119, 80, 239, 242, 140,
    36, 94, 40, 112, 150, 74, 64,
]);
const PACK_PTX_SHA256: Option<[u8; 32]> = Some([
    1, 89, 40, 237, 226, 2, 66, 198, 49, 81, 48, 123, 213, 2, 191, 152, 244, 251, 88, 11, 173, 43, 125, 52, 114, 238,
    187, 161, 18, 149, 48, 179,
]);
const PACK_PTX_BYTES: Option<usize> = Some(8276);
const PACK_PTX: &[u8] = concat!(include_str!("ple_bf16_pack.ptx"), "\0").as_bytes();
const PTX_BYTES: Option<usize> = Some(19699);
const PTX: &[u8] = concat!(include_str!("ple_native_batch.ptx"), "\0").as_bytes();
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PleBf16Mode {
    HighOnly,
    HighAndLow,
}
pub struct PleBatchQueue<'ctx> {
    capacity: usize,
    sizes: [usize; 15],
    context: &'ctx Context<'ctx>,
    buffers: [Option<DeviceBuffer<'ctx>>; 15],
    pack_module: Option<KernelModule>,
    module: Option<KernelModule>,
    mode: PleBf16Mode,
    failed: bool,
}
/// The three host sources of one PLE batch: the per-row embeddings, the residual streams and the committed history.
#[derive(Clone, Copy)]
pub struct PleBatchSources<'a> {
    pub embedding: &'a [f32],
    pub streams: &'a [f32],
    pub history: &'a [f32],
}
pub struct PleBatchRow {
    pub streams: Box<[f32]>,
    pub history: Box<[f32]>,
}
pub struct PleBatchCompletion<'loan, 'ctx> {
    owner: &'loan mut PleBatchQueue<'ctx>,
    rows: usize,
    next: usize,
    flags: Box<[u32]>,
}
enum Command {
    Kernel { index: usize, grid: u32, block: u32, args: Box<KernelArguments> },
    Gemm { input: BufferHandle, weight: BufferHandle, output: BufferHandle, rows: i32, n: i32, alpha: f32, beta: f32 },
}

mod assets_fn;
#[allow(unused_imports)]
use assets_fn::assets;
mod impl_drop_for_plebatchqueue;
mod impl_plebatchqueue;
#[allow(unused_imports)]
use impl_drop_for_plebatchqueue::ScanExtent;
#[allow(unused_imports)]
use impl_drop_for_plebatchqueue::decode;
#[allow(unused_imports)]
use impl_drop_for_plebatchqueue::float_owner;
#[allow(unused_imports)]
use impl_drop_for_plebatchqueue::float_staging;
#[allow(unused_imports)]
use impl_drop_for_plebatchqueue::push;
#[allow(unused_imports)]
use impl_drop_for_plebatchqueue::scan;
#[allow(unused_imports)]
use impl_drop_for_plebatchqueue::staging;
