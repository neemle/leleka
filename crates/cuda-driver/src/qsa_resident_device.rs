//! Real-arena resident continuation. No host state image or fake pending state.
use super::*;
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

#[path = "qsa_resident_device/impl_originalqsapromptdevice.rs"]
mod impl_originalqsapromptdevice;
#[allow(unused_imports)]
pub(crate) use impl_originalqsapromptdevice::kv_stage_spans_of;
#[path = "qsa_resident_device/impl_originalqsapromptdevice_2.rs"]
mod impl_originalqsapromptdevice_2;
#[path = "qsa_resident_device/impl_originalqsaresidentselection.rs"]
mod impl_originalqsaresidentselection;
