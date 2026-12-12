//! Real-arena resident continuation. No host state image or fake pending state.
use super::{
    ArenaRows, B, CAP, Context, DECODE_POSTOPS, DeviceBuffer, Error, GATE_PTX, GATE_SHA, INDEX, IndexProgramSpans,
    KernelArguments, KernelModule, Module, NativeBatchWorkspace, OriginalDeviceBlock, OriginalDeviceGrRead,
    OriginalQsaPromptDevice, OriginalQsaPromptWeights, POSTOPS, PrefillPhase, ProjectionSpans, ProjectionWeight,
    QsaNativeKind, QsaNativePacking, QsaNativeWeight, QsaPromptIndexWorkspace, QsaWidths, RESERVE, Result, S, SCRATCH,
    SELECT, arena_span, combine, common, ffi, max_blocks, sizes,
};
use crate::qsa_prompt_index::{
    OriginalQsaIndexBatch, OriginalQsaIndexCheckpoint, OriginalQsaResidentIndex, ResidentContinuation,
};
use crate::qsa_prompt_kv::{
    OriginalQsaMappedAppend, OriginalQsaMappedJournal, OriginalQsaMappedPrefix, OriginalQsaResidentTransport,
};
/// The mapped journal and the transport stage one resident chunk append writes, with the prefix it extends.
pub struct OriginalQsaResidentAppendTarget<'a, 'ctx> {
    pub kv: &'a mut OriginalQsaMappedJournal<'ctx>,
    pub stage: &'a mut OriginalQsaResidentTransport<'ctx>,
    pub prior: &'a OriginalQsaMappedPrefix,
}
pub struct OriginalQsaResidentSelection<'lease, 'index, 'weights, 'arena, 'loan, 'ctx> {
    owner: &'lease mut OriginalQsaPromptDevice<'ctx>,
    read: OriginalDeviceGrRead<'arena, 'loan, 'ctx>,
    p0: u32,
    batch: OriginalQsaIndexBatch<'index, 'weights, 'ctx>,
}

/// Closed resident-only producer: four 4B placeholders instead of a duplicate
/// 33MiB canonical image. Actual image is exclusively placed only while used.
pub struct OriginalQsaResidentPromptDevice<'ctx> {
    inner: OriginalQsaPromptDevice<'ctx>,
}

mod original_qsa_prompt_device;
pub(crate) use original_qsa_prompt_device::kv_stage_spans_of;
mod qsa_prompt_device_resident_bring_up;
mod qsa_resident_prompt_device_prepare;
