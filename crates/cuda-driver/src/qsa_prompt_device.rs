//! Physical Original QSA prompt pipeline. Opaque selection retains the actual
//! affine GR read and immutable completed index; no Buffer/address certificate.
use super::{
    A, ArenaRows, Arguments, CAP, Context, DECODE_POSTOPS, DeviceBuffer, Error, INDEX, IndexProgramSpans, Launch,
    Module, NativeBatchWorkspace, POSTOPS, QsaIndexPrior, QsaPromptIndexState, QsaPromptIndexWorkspace, RESERVE,
    Result, SELECT, combine, ffi, max_blocks, sizes,
};
use crate::original_prefill_arena::OriginalPromptSpan as S;
use crate::original_prefill_layout::PrefillPhase;
use crate::ple_batch_ffi::{BatchArg as B, KernelArguments, KernelModule};
use crate::{
    CompletedQsaKvAppend, OriginalDeviceBlock, OriginalDeviceGrRead, QsaAttendedKv, QsaKvSnapshot, QsaNativeKind,
    QsaNativePacking, QsaNativeWeight, QsaPromptAttention, QsaPromptKv, QsaPromptStage,
};
const SCRATCH: usize = 64 << 20;
const GATE_PTX: &[u8] = concat!(include_str!("qsa_prompt_device_gate.ptx"), "\0").as_bytes();
const GATE_SHA: [u8; 32] = [
    0x69, 0xf0, 0x3b, 0xe1, 0x7d, 0xb1, 0x7a, 0xba, 0x2f, 0x82, 0x8c, 0xf4, 0x37, 0x91, 0x0a, 0x4d, 0xb6, 0x63, 0x23,
    0x97, 0x3d, 0xaa, 0x8b, 0x1a, 0x45, 0x9c, 0x24, 0x18, 0xf9, 0x11, 0x45, 0xd4,
];
pub struct OriginalQsaPromptDevice<'ctx> {
    context: &'ctx Context<'ctx>,
    capacity: usize,
    packing: QsaNativePacking,
    index: Option<QsaPromptIndexWorkspace<'ctx>>,
    scratch: Option<DeviceBuffer<'ctx>>,
    steps: Option<DeviceBuffer<'ctx>>,
    dequant: Option<KernelModule>,
    pack: Option<KernelModule>,
    gate: Option<KernelModule>,
    failed: bool,
}
pub struct OriginalQsaPromptWeights<'w, 'ctx> {
    pub projections: [&'w DeviceBuffer<'ctx>; 6],
    pub kinds: [QsaNativeKind; 4],
    pub norms: [&'w DeviceBuffer<'ctx>; 4],
}
/// The index image before a chunk and the position the chunk starts at.
#[derive(Clone, Copy)]
pub struct QsaChunkPrior<'a> {
    pub first_position: u32,
    pub image: QsaIndexPrior<'a>,
}
/// The KV and the stage one chunk append writes, with the snapshot it extends.
pub struct QsaKvAppendTarget<'a, 'ctx> {
    pub kv: &'a mut QsaPromptKv<'ctx>,
    pub stage: &'a mut QsaPromptStage<'ctx>,
    pub prior: &'a QsaKvSnapshot,
}
/// The weight of one native projection: its span, quantization (`None`: BF16) and `output_width x input_width` shape.
#[derive(Clone, Copy)]
struct ProjectionWeight {
    handle: ffi::BufferHandle,
    kind: Option<QsaNativeKind>,
    output_width: usize,
    input_width: usize,
}
/// The activation span a native projection reads and the span it writes.
#[derive(Clone, Copy)]
struct ProjectionSpans {
    input: ffi::BufferHandle,
    output: ffi::BufferHandle,
}
pub struct OriginalQsaDeviceSelection<'lease, 'arena, 'loan, 'ctx> {
    owner: &'lease mut OriginalQsaPromptDevice<'ctx>,
    read: OriginalDeviceGrRead<'arena, 'loan, 'ctx>,
    p0: u32,
    state: QsaPromptIndexState,
}

#[path = "qsa_resident_device.rs"]
mod resident_device;
pub(crate) use resident_device::kv_stage_spans_of;
pub use resident_device::{
    OriginalQsaResidentAppendTarget, OriginalQsaResidentPromptDevice, OriginalQsaResidentSelection,
};

#[path = "qsa_prompt_device/context.rs"]
mod context;
#[allow(unused_imports)]
use context::arena_span;
#[allow(unused_imports)]
use context::common;
#[allow(unused_imports)]
use context::native_block;
#[allow(unused_imports)]
use context::native_entry;
#[path = "qsa_prompt_device/device_phases.rs"]
mod device_phases;
#[path = "qsa_prompt_device/device_prepare.rs"]
mod device_prepare;
#[path = "qsa_prompt_device/original_qsa_prompt_device.rs"]
mod original_qsa_prompt_device;
#[path = "qsa_prompt_device/project_phases.rs"]
mod project_phases;
#[path = "qsa_prompt_device/selection_completion.rs"]
mod selection_completion;
