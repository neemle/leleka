//! The real owners behind `NativeServePort`: the serving host of the Original verified-window decode.
//!
//! One `OriginalServeHost` lives for one decode phase (one request). It borrows the target session, the
//! MTP draft session, the prompt executor (which owns the MTP actor), the penalty-history stage, the PLE
//! operator source and the routed-expert pool, and it implements every callback the serve port demands:
//!
//! * `validate_current` / `checkpoint_target` / `restore_target` over the committed-lineage ledger;
//! * `run_window`: window PLE rows, the literal penalty-history tail plus request sampling, and the
//!   expert pool callback around `Verifier::run`;
//! * `publish_committed`: after the commit event, the twelve resident QSA witnesses are read from the
//!   verifier's own journal and the accepted rows are published to the session (position, predecessors,
//!   witnesses; the recurrent GDN/PLE state follows at `settle_state`);
//! * `draft_committed`: the literal `MtpDrafter::draft_from_verifier` over the published branch;
//! * `stage_draft_history` / `restore_draft` / `drain_draft` over the MTP actor and the draft session.
//!
//! Nothing here computes a model number or certifies one: it moves the owners' own receipts between each
//! other in the order generate.cpp does, and refuses every receipt that does not match the session.
use super::{
    contract::{Error, Result, Stage},
    dense_weight_cache::DenseWeightCache,
    executor::original_prompt::OriginalPromptExecutor,
    gdn::GdnPrior,
    input::{InputStage, PlePrior},
    kar_ple_cache::KarPleCache,
    original_mtp_verified_adapter::{
        DraftLaunch, MtpDraftOwners, OriginalCommittedMtpReceipt, OriginalLaunchedMtpDraft,
    },
    original_serve_engine::DraftCompletion,
    original_serve_ledger::{LedgerCheckpoint, ServeLedger},
    original_serve_native::NativeServeHost,
    original_serve_pool::OriginalServePool,
    original_serve_profile as profile,
    original_serve_verifier::{ServeFailure, driver_error, read_ple_history},
    output_native::OriginalNativePenaltyHistory,
    session::{
        QwenSession, TargetStepOrigin,
        original_prompt::draft::{OriginalDraftCheckpoint, OriginalDraftSession},
    },
};
use crate::model_binding::qwen4exp_input::{BoundLayerKind, ModelBinding};
use leleka_cuda_driver::{
    AcceptedWindow, Context, DeviceBuffer, NativeHeadSelection, OriginalGpuEvent, OriginalMtpFullPolicy,
    OriginalNativeHeadGraphResources, OriginalVerifier, OriginalVerifyGraphResources, OriginalVerifyQsaJournal,
    OriginalVerifyWindow, OriginalVerifyWindowResult, SamplerParams, SamplerPath,
};
use std::rc::Rc;

/// What the request asked of the sampler: the CPU-reference parameters mapped field for field, the kernel
/// path chosen once from the environment.
#[derive(Clone, Copy, Debug)]
pub(in crate::qwen_forward) struct RequestSampling {
    pub(in crate::qwen_forward) params: SamplerParams,
    pub(in crate::qwen_forward) path: SamplerPath,
}

/// The ending state of a host: what the stack needs to decide whether the physical owners need a repair
/// and whether the session can serve another request without a reset.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::qwen_forward) struct HostOutcome {
    /// The ledger saw an inconsistency (a failed publication, an unrecoverable restore).
    pub(in crate::qwen_forward) failed: bool,
    /// A window ran whose physical effects were never published: the QSA owners need their rollback.
    pub(in crate::qwen_forward) dirty: bool,
    /// The session's recurrent GDN/PLE priors lag its position (see `settle_state`).
    pub(in crate::qwen_forward) state_lag: bool,
    pub(in crate::qwen_forward) position: u64,
}

pub(in crate::qwen_forward) struct OriginalServeHost<'a, 'ctx> {
    binding: &'a ModelBinding,
    dense: &'a DenseWeightCache<'ctx>,
    context: &'ctx Context<'ctx>,
    session: &'a mut QwenSession<'ctx>,
    draft: &'a mut OriginalDraftSession<'ctx>,
    executor: &'a mut OriginalPromptExecutor<'ctx>,
    kar: Option<&'a mut KarPleCache<'ctx>>,
    history: &'a mut OriginalNativePenaltyHistory<'ctx>,
    pool: &'a mut dyn OriginalServePool<'ctx>,
    /// A second reference to the verifier's QSA journal, only to read the committed mapped prefixes.
    qsa: Rc<OriginalVerifyQsaJournal<'ctx>>,
    /// Model layer index of journal layer `i`.
    slots: [usize; 12],
    ple_history: &'a DeviceBuffer<'ctx>,
    policy: &'a OriginalMtpFullPolicy,
    sampling: RequestSampling,
    ledger: ServeLedger,
    /// The session origin the last window started from (the draft receipt names it).
    window_origin: Option<TargetStepOrigin>,
    /// A draft launched behind the enqueued commit, completed after the publication (`launch_draft`).
    launched: Option<OriginalLaunchedMtpDraft>,
    /// The round whose adaptive swaps are still to be planned and queued (`LELEKA_SERVE_ADAPT_DEFER`, default on): the
    /// host does that
    /// work while the GPU runs the draft instead of before the commit and the draft are enqueued.
    deferred_adaptation: Option<u64>,
    /// The token the next window starts with (the accepted row's sampled id), noted when the draft launches.
    next_input: Option<i32>,
}

/// Everything a host borrows, in one place so the stack can build it in one expression.
pub(in crate::qwen_forward) struct HostOwners<'a, 'ctx> {
    pub(in crate::qwen_forward) binding: &'a ModelBinding,
    pub(in crate::qwen_forward) dense: &'a DenseWeightCache<'ctx>,
    pub(in crate::qwen_forward) context: &'ctx Context<'ctx>,
    pub(in crate::qwen_forward) session: &'a mut QwenSession<'ctx>,
    pub(in crate::qwen_forward) draft: &'a mut OriginalDraftSession<'ctx>,
    pub(in crate::qwen_forward) executor: &'a mut OriginalPromptExecutor<'ctx>,
    pub(in crate::qwen_forward) kar: Option<&'a mut KarPleCache<'ctx>>,
    pub(in crate::qwen_forward) history: &'a mut OriginalNativePenaltyHistory<'ctx>,
    pub(in crate::qwen_forward) pool: &'a mut dyn OriginalServePool<'ctx>,
    pub(in crate::qwen_forward) qsa: Rc<OriginalVerifyQsaJournal<'ctx>>,
    pub(in crate::qwen_forward) slots: [usize; 12],
    pub(in crate::qwen_forward) ple_history: &'a DeviceBuffer<'ctx>,
    pub(in crate::qwen_forward) policy: &'a OriginalMtpFullPolicy,
}

#[cfg(test)]
mod tests;

mod request_sampling;
#[allow(unused_imports)]
use request_sampling::adapt_defer;
#[allow(unused_imports)]
use request_sampling::operator_line;
#[allow(unused_imports)]
use request_sampling::serial_publish;
mod ple_on_chain;
mod run_window_steps;
use run_window_steps::{report_window, run_pool_group};
mod original_serve_host_native_serve_host;
