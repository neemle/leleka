//! Whole layer-major Original prefill on one actual affine arena. The target
//! result stays pending until the real MTP forward owner joins publication.
//! This is an unselected source port, not a serving qualification.
use super::super::original_mtp_full_owner::{
    DraftAttachmentTables, DraftAttachmentTarget, OriginalMtpFullAssembly, OriginalMtpFullOwner, OriginalMtpLoadError,
    RtMtpLoad,
};
use super::super::output::OriginalPromptSample;
use super::super::prompt_device_rows::{
    OriginalDraftKvPending, OriginalPromptDraftOutcome, PromptWeights, QsaLayerDevices, RowsUpload,
};
use super::super::prompt_device_rows::{
    PromptDeviceFinal, PromptDeviceNormedRows, PromptDeviceRows, PromptDeviceSource,
};
use super::super::qsa_index::prompt_device::resident_device::{
    ResidentQsaLayer, ResidentQsaOwners, ResidentQsaPrior, SpanExport,
};
use super::super::session::original_prompt::draft::{OriginalDraftCheckpoint, OriginalDraftSession};
use super::super::session::original_prompt::{
    OriginalPromptInput, OriginalPromptTxn, OriginalSessionCheckpoint, ParkedBlock, ParkedSession,
};
use super::super::{
    dense_weight_cache::DenseWeightCache,
    moe_weight_cache::{MoeWeightCache, RetainedOriginalMtpWeights},
};
use super::{
    BindingIdentity, BoundLayerKind, Dimension, Error, InputStage, KarPleCache, LayerId, ModelBinding, QwenSession,
    Result, Stage, TargetStepOrigin, TokenId,
};
#[path = "original_prompt_embedding.rs"]
pub(in crate::qwen_forward) mod embedding;
use super::super::input::StagedInput;
use super::super::prefill_profile::{self as prof, Stage as PStage};
use embedding::OriginalPromptEmbedding;
use leleka_cuda_driver::{
    Context, GrNativeProfile, OriginalGdnPromptDevice, OriginalMtpPrefill, OriginalMtpRetainedScalarWeights,
    OriginalMtpScalarPolicy, OriginalMtpScalarPrefill, OriginalPrefillArena, OriginalPromptDevice,
    OriginalQsaResidentAttention, OriginalQsaResidentPromptDevice, OriginalQsaResidentTransport, PleBf16Mode,
    PromptInputStage, QsaNativePacking,
};

pub(in crate::qwen_forward) struct OriginalPromptExecutor<'ctx> {
    pub(in crate::qwen_forward) context: &'ctx Context<'ctx>,
    binding: BindingIdentity,
    capacity: usize,
    fused: bool,
    prompt: Option<OriginalPromptDevice<'ctx>>,
    gdn: Option<OriginalGdnPromptDevice<'ctx>>,
    qsa: Option<OriginalQsaResidentPromptDevice<'ctx>>,
    transport: Option<OriginalQsaResidentTransport<'ctx>>,
    attention: Option<OriginalQsaResidentAttention<'ctx>>,
    mtp_prefill: Option<OriginalMtpPrefill<'ctx>>,
    mtp_scalar: Option<OriginalMtpScalarPrefill<'ctx>>,
    mtp_scalar_weights: Option<std::rc::Rc<OriginalMtpRetainedScalarWeights<'ctx>>>,
    mtp_weights: Option<RetainedOriginalMtpWeights<'ctx>>,
    // Installed only through `install_full_mtp`: this full owner and the
    // returned draft session share the literal MtpDrafter physical ring.
    mtp_full: Option<OriginalMtpFullOwner<'ctx>>,
    max_t: usize,
    layers: [Option<ResidentQsaLayer<'ctx>>; 48],
    failed: bool,
}
enum Carrier<'w, 'arena, 'loan, 'ctx> {
    Plain(PromptDeviceRows<'static, 'arena, 'loan, 'ctx>),
    Normed(PromptDeviceNormedRows<'w, 'static, 'arena, 'loan, 'ctx>),
}
/// Affine pending target. Discarding it restores the real physical accepted
/// prefix; no public target-only commit can expose an unwarmed draft session.
pub(in crate::qwen_forward) struct OriginalPromptPending<'session, 'program, 'ctx> {
    txn: Option<OriginalPromptTxn<'session, 'ctx>>,
    binding: &'program ModelBinding,
    dense: &'program DenseWeightCache<'ctx>,
    layers: &'program mut [Option<ResidentQsaLayer<'ctx>>; 48],
    checkpoint: OriginalSessionCheckpoint<'ctx>,
    failed: &'program mut bool,
    completed: PromptDeviceFinal,
    sample: OriginalPromptSample,
    draft_kv: OriginalDraftKvPending,
    draft: &'program mut OriginalDraftSession<'ctx>,
    draft_checkpoint: OriginalDraftCheckpoint,
}
/// What one prompt chunk reads and fills outside its transaction: the model binding and dense weights, the KAR PLE
/// cache, the MoE weight cache and the prefill arena.
pub(in crate::qwen_forward) struct PromptResources<'program, 'stores, 'loan, 'ctx> {
    pub(in crate::qwen_forward) binding: &'program ModelBinding,
    pub(in crate::qwen_forward) dense: &'program DenseWeightCache<'ctx>,
    pub(in crate::qwen_forward) kar: Option<&'stores mut KarPleCache<'ctx>>,
    pub(in crate::qwen_forward) moe: &'stores mut MoeWeightCache<'ctx>,
    pub(in crate::qwen_forward) arena: &'stores mut OriginalPrefillArena<'loan, 'ctx>,
}
/// The session a prompt chunk is admitted into and the rows it takes: the prompt input and how many rows of it.
pub(in crate::qwen_forward) struct PromptAdmission<'session, 'source, 'ctx> {
    pub(in crate::qwen_forward) session: &'session mut QwenSession<'ctx>,
    pub(in crate::qwen_forward) source: &'source std::rc::Rc<OriginalPromptInput>,
    pub(in crate::qwen_forward) count: usize,
}
/// How the draft KV of a chunk is recorded: the draft session, the embedding and scalar policy it uses, and the probe
/// that cancels the recording.
pub(in crate::qwen_forward) struct DraftRecording<'program, 'inputs, 'ctx, Cancel: FnMut() -> bool> {
    pub(in crate::qwen_forward) session: &'program mut OriginalDraftSession<'ctx>,
    pub(in crate::qwen_forward) embedding: &'inputs OriginalPromptEmbedding<'ctx>,
    pub(in crate::qwen_forward) policy: &'inputs OriginalMtpScalarPolicy,
    pub(in crate::qwen_forward) cancelled: Cancel,
}
/// The prompt rows one chunk covers: their tokens, the position of the first and the input they come from.
struct PromptWindow<'a> {
    tokens: &'a [TokenId],
    first_position: u64,
    source: &'a std::rc::Rc<OriginalPromptInput>,
}
/// The three prompt actions the batched path does not own (verifier windows, the final seed, session checkpoints).
/// Defaults refuse: those belong to the Original Verifier / serving owner, which hands its own implementation in.
pub(in crate::qwen_forward) trait OriginalPromptHooks {
    fn verify_window(&mut self, _first: usize, _count: usize) -> Result<()> {
        Err(Error::Unsupported(Stage::Session))
    }
    fn final_seed(&mut self, _first: usize) -> Result<()> {
        Err(Error::Unsupported(Stage::Session))
    }
    fn checkpoint(&mut self, _end: usize) -> Result<()> {
        Err(Error::Unsupported(Stage::Session))
    }
}
/// Hooks that refuse everything except an all-batched plan.
pub(in crate::qwen_forward) struct NoPromptHooks;
/// The Original's prompt scheduler caller: `generate.cpp`'s request loop over `Prefill::run`. A
/// [`PromptPlan`](crate::backend::original_prompt::PromptPlan) is walked by `drive`; every `Batched` action is one
/// real `OriginalPromptExecutor::forward` + `publish` transaction on the shared arena/session/draft, so the chunk loop
/// of `Prefill::run` is the action sequence. This is an unselected source owner: nothing in `backend` constructs it.
pub(in crate::qwen_forward) struct OriginalPromptComposer<'a, 'arena, 'ctx> {
    pub executor: &'a mut OriginalPromptExecutor<'ctx>,
    pub binding: &'a ModelBinding,
    pub dense: &'a DenseWeightCache<'ctx>,
    pub session: &'a mut QwenSession<'ctx>,
    pub source: &'a std::rc::Rc<OriginalPromptInput>,
    pub kar: Option<&'a mut KarPleCache<'ctx>>,
    pub moe: &'a mut MoeWeightCache<'ctx>,
    pub arena: &'a mut OriginalPrefillArena<'arena, 'ctx>,
    pub draft: &'a mut OriginalDraftSession<'ctx>,
    pub embedding: &'a OriginalPromptEmbedding<'ctx>,
    pub policy: &'a OriginalMtpScalarPolicy,
    /// `should_stop` of the Original; also forwarded into every chunk's draft-KV recording.
    pub cancel: &'a mut dyn FnMut() -> bool,
    pub hooks: &'a mut dyn OriginalPromptHooks,
    /// The last chunk's publication (new origin and the known-next sample), for the caller's first decode window.
    pub last_published: Option<(TargetStepOrigin, Option<TokenId>)>,
}

#[path = "executor_original_prompt/executor_construction_operands.rs"]
mod executor_construction_operands;
pub(in crate::qwen_forward) use executor_construction_operands::{ExecutorSizing, ExecutorTarget};
#[path = "executor_original_prompt/prompt_chunk_operands.rs"]
mod prompt_chunk_operands;
pub(in crate::qwen_forward) use prompt_chunk_operands::{
    ChunkCaches, ChunkDraft, PromptChunkSource, PromptChunkTarget,
};
#[allow(unused_imports)]
use prompt_chunk_operands::{ChunkInFlight, ChunkRollback, ChunkWork, OpenChunk};
#[path = "executor_original_prompt/staged_input_enabled.rs"]
mod staged_input_enabled;
#[allow(unused_imports)]
use staged_input_enabled::staged_input_enabled;
#[path = "executor_original_prompt/original_prompt_executor.rs"]
mod original_prompt_executor;
#[path = "executor_original_prompt/original_prompt_executor_drop.rs"]
mod original_prompt_executor_drop;
#[allow(unused_imports)]
use original_prompt_executor_drop::driver_error;
#[allow(unused_imports)]
pub(in crate::qwen_forward) use original_prompt_executor_drop::run_original_prompt;
