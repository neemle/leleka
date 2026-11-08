//! Typed bridge from a completed native verifier window to Original MTP.
//! `generate.cpp` commits the accepted target rows before it asks MTP to draft
//! again. These receipts encode that order, so a pre-commit verifier window
//! cannot accidentally launch a draft against an unpublished target branch.

use super::{
    contract::{Error, Result},
    executor::{TargetStepProduct, original_prompt::OriginalPromptExecutor},
    session::{
        QwenSession, TargetStepOrigin,
        original_prompt::draft::{OriginalDraftSession, WindowOrigins},
    },
};
use crate::model_binding::qwen4exp_input::{BindingIdentity, ModelBinding};
use leleka_cuda_driver::{
    AcceptedWindow, CompletedOriginalMtpDraft, Context, DraftTarget, NativeHeadSelection, OriginalGpuEvent,
    OriginalMtpFullPolicy, OriginalVerifyWindow, RepeatRowWindow, SamplerParams,
};

/// One completed `Verifier::run` receipt, before the target commit. It owns
/// the actual residual window and sampled target rows; the caller may only
/// transform it into `OriginalCommittedMtpReceipt` after verifier commit has
/// advanced the real target session.
pub(in crate::qwen_forward) struct OriginalVerifiedMtpReceipt<'ctx> {
    binding: BindingIdentity,
    context: &'ctx Context<'ctx>,
    window: OriginalVerifyWindow<'ctx>,
    selection: NativeHeadSelection,
    before: TargetStepOrigin,
    first: usize,
    accepted_row: usize,
}

/// The same physical verifier window after its target `commit(a + 1)`.
/// Target publication belongs to the verifier owner; this is a validation
/// receipt, not a target-state mutator.
pub(in crate::qwen_forward) struct OriginalCommittedMtpReceipt<'ctx> {
    binding: BindingIdentity,
    context: &'ctx Context<'ctx>,
    window: OriginalVerifyWindow<'ctx>,
    selection: NativeHeadSelection,
    before: TargetStepOrigin,
    committed: TargetStepOrigin,
    accepted_row: usize,
}

/// Completed source draft kept as one opaque receipt. Prediction IDs,
/// probabilities, physical MTP snapshot, and the exact committed target
/// branch remain inseparable until the next target verifier consumes it.
pub(in crate::qwen_forward) struct OriginalMtpDraftReceipt<'ctx> {
    binding: BindingIdentity,
    context: &'ctx Context<'ctx>,
    origin: TargetStepOrigin,
    completed: CompletedOriginalMtpDraft<'ctx>,
}

/// A draft launched behind an enqueued, not yet published commit (`launch_committing_mtp`). It names the branch the
/// session stood on and the one the commit publishes; `finish_committing_mtp` completes it only once the session
/// holds exactly that second origin.
pub(in crate::qwen_forward) struct OriginalLaunchedMtpDraft {
    binding: BindingIdentity,
    before: TargetStepOrigin,
    prospective: TargetStepOrigin,
}

mod driver_error_fn;
mod impl_originalmtpdraftreceipt;
mod impl_originalpromptexecutor;
#[allow(unused_imports)]
use driver_error_fn::driver_error;
