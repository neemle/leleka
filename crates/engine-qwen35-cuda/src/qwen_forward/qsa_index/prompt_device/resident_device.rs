//! Genuine resident layer coordinator. Ordinary completed rows carry bounded
//! provenance, not a host image or an intermediate canonical index snapshot.
//! Root session adapter validates the actual Attention(layer) physical read and
//! stores all twelve actual seals before joint target/draft publication.
use super::super::super::{input::InputReady, session::QwenSession};
use super::{
    Bf16ProjectionShape, BindingIdentity, BlockQuery, CompletedQsaKvAppend, Context, DenseFormat, DenseWeightCache,
    DeviceBuffer, Directory, DriverError, Error, GrRole, InputBindingError, LayerId, ModelBinding,
    NativeBatchWorkspace, OriginalDeviceBlock, OriginalDeviceGrRead, OriginalQsaDeviceSelection,
    OriginalQsaPromptDevice, OriginalQsaPromptWeights, Position, ProjectionKind, ProjectionSources, ProjectionSpec,
    PromptChunkOwners, PromptDevices, PromptWeights, Q5KProjectionShape, Q6KProjectionShape, QsaAttendBuffers,
    QsaChunkPrior, QsaGated, QsaIndexKeyCache, QsaIndexPrior, QsaInputLease, QsaInputScratch, QsaKvAppendTarget,
    QsaLayerProjection, QsaMatrixKind, QsaMatrixLayout, QsaMatrixRole, QsaNativeKind, QsaOwner, QsaPrior,
    QsaPromptIndexState, QsaPromptKv, QsaResident, QsaSelectedCache, QsaSelectionRequest, QsaWeights, QwenChunkTxn,
    QwenStepTxn, Rc, ResidualReady, Result, Stage, TargetStepOrigin, TokenLayer, allocate, check_prompt_shapes,
    context, device_error, download, native, project, project_scratch_out_numeric, prompt_projections, upload,
    validate_values,
};
use leleka_cuda_driver::{
    OriginalQsaIndexBatch, OriginalQsaIndexCheckpoint, OriginalQsaResidentAppendTarget, OriginalQsaResidentIndex,
    QsaNativeWeight, ResidentContinuation,
};
use leleka_cuda_driver::{
    OriginalQsaMappedAppend, OriginalQsaMappedJournal, OriginalQsaMappedPrefix, OriginalQsaResidentTransport,
};
use leleka_cuda_driver::{OriginalQsaResidentAttention, OriginalQsaResidentPromptDevice, OriginalQsaResidentSelection};
struct Prior<'ctx> {
    binding: BindingIdentity,
    owner: QsaOwner,
    origin: TargetStepOrigin,
    layer: LayerId,
    provider: Rc<QsaWeights>,
    index: OriginalQsaIndexCheckpoint<'ctx>,
    kv: OriginalQsaMappedPrefix,
}

#[derive(Clone)]
pub(in crate::qwen_forward) struct ResidentQsaPrior<'ctx>(Rc<Prior<'ctx>>);
/// One layer's share of a parked block: the host K/V pages and the pooled index rows of `tokens` cells from
/// `first_token` (prefix cache; plain bytes, no lineage).
pub(in crate::qwen_forward) struct ParkedLayerSpan {
    pub(in crate::qwen_forward) first_token: usize,
    pub(in crate::qwen_forward) tokens: usize,
    pub(in crate::qwen_forward) kv: Vec<u8>,
    pub(in crate::qwen_forward) index: Vec<u8>,
}
/// How a layer's span is read out for the prefix cache; both give the same bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::qwen_forward) enum SpanExport {
    /// Each read drains the context itself and fills a zeroed buffer (the reference path).
    Checked,
    /// The caller drained the context once for all the layers of the park: the reads skip their own drain and write
    /// buffers that are not zeroed first (`LELEKA_PREFIX_PARK_FAST`).
    Drained,
}
/// A parked prefix to install into a resident layer: the layer's spans up to the position `end`, and the tail of its
/// index checkpoint at that position.
#[derive(Clone, Copy)]
pub(in crate::qwen_forward) struct ParkedPrefix<'a> {
    pub(in crate::qwen_forward) tail: &'a [u8],
    pub(in crate::qwen_forward) spans: &'a [&'a ParkedLayerSpan],
    pub(in crate::qwen_forward) end: usize,
}
pub(in crate::qwen_forward) struct ResidentQsaLayer<'ctx> {
    context: &'ctx Context<'ctx>,
    index: OriginalQsaResidentIndex<'ctx>,
    kv: OriginalQsaMappedJournal<'ctx>,
    current: ResidentQsaPrior<'ctx>,
}
/// The model binding, dense weight cache and original session a resident QSA layer prepares and completes against.
#[derive(Clone, Copy)]
pub(in crate::qwen_forward) struct ResidentQsaOwners<'a, 'weights, 'ctx> {
    pub(in crate::qwen_forward) binding: &'a ModelBinding,
    pub(in crate::qwen_forward) cache: &'weights DenseWeightCache<'ctx>,
    pub(in crate::qwen_forward) session: &'a QwenSession<'ctx>,
}
/// What the device-side prepare of a resident QSA layer consumes: the prompt producer, the physical read and the
/// native batch workspace.
pub(in crate::qwen_forward) struct ResidentPrepareDevices<'lease, 'a, 'arena, 'loan, 'ctx> {
    pub(in crate::qwen_forward) producer: &'lease mut OriginalQsaResidentPromptDevice<'ctx>,
    pub(in crate::qwen_forward) read: OriginalDeviceGrRead<'arena, 'loan, 'ctx>,
    pub(in crate::qwen_forward) workspace: &'a mut NativeBatchWorkspace<'ctx>,
}
/// What the device-side completion of a resident QSA layer drives: the native batch workspace, the KV transport
/// stage and the attention.
pub(in crate::qwen_forward) struct ResidentCompleteDevices<'a, 'ctx> {
    pub(in crate::qwen_forward) workspace: &'a mut NativeBatchWorkspace<'ctx>,
    pub(in crate::qwen_forward) stage: &'a mut OriginalQsaResidentTransport<'ctx>,
    pub(in crate::qwen_forward) attention: &'a mut OriginalQsaResidentAttention<'ctx>,
}
pub(in crate::qwen_forward) struct ResidentQsaSelection<'lease, 'index, 'weights, 'arena, 'loan, 'ctx> {
    binding: BindingIdentity,
    origin: TargetStepOrigin,
    context: &'ctx Context<'ctx>,
    layer: LayerId,
    prior: ResidentQsaPrior<'ctx>,
    provider: Rc<QsaWeights>,
    identities: Vec<TokenLayer>,
    selected: OriginalQsaResidentSelection<'lease, 'index, 'weights, 'arena, 'loan, 'ctx>,
    kv: &'index mut OriginalQsaMappedJournal<'ctx>,
}
pub(in crate::qwen_forward) struct ResidentQsaCompleted<'index, 'weights, 'ctx> {
    binding: BindingIdentity,
    origin: TargetStepOrigin,
    context: &'ctx Context<'ctx>,
    layer: LayerId,
    prior: ResidentQsaPrior<'ctx>,
    provider: Rc<QsaWeights>,
    identities: Vec<TokenLayer>,
    index: OriginalQsaIndexBatch<'index, 'weights, 'ctx>,
    kv: &'index mut OriginalQsaMappedJournal<'ctx>,
    appended: OriginalQsaMappedAppend,
}
/// Affine permit retains the actual mutable layer and validated consuming seal.
/// Gathering all twelve permits precedes every infallible assignment.
pub(in crate::qwen_forward) struct ResidentQsaPublication<'layer, 'ctx> {
    layer: &'layer mut ResidentQsaLayer<'ctx>,
    seal: ResidentQsaSeal<'ctx>,
}
pub(in crate::qwen_forward) struct ResidentQsaSeal<'ctx> {
    context: &'ctx Context<'ctx>,
    previous: ResidentQsaPrior<'ctx>,
    next: ResidentQsaPrior<'ctx>,
    accepted: usize,
}
/// A provisional bounded row borrows the actual completed whole-layer owner;
/// no caller position or final index image can create an earlier state.
pub(in crate::qwen_forward) struct ResidentQsaRow<'row, 'ctx> {
    _prior: &'row ResidentQsaPrior<'ctx>,
    identity: TokenLayer,
    kv: OriginalQsaMappedPrefix,
}

mod scalar;
pub(in crate::qwen_forward) use scalar::{ResidentQsaScalar, ResidentQsaScalarReady};

mod resident_qsa_completed;
pub(in crate::qwen_forward) use resident_qsa_completed::ResidentSealOwners;
mod resident_qsa_layer;
mod resident_qsa_prior;
mod resident_qsa_span_export_and_seal;
