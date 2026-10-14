//! Remaining outer `strata::core::MtpDrafter` lifecycle contract.
//!
//! Source-only, private and UNSELECTED. Actual GPU graph/forward ownership lives
//! in `mtp_original_full_drafter`, and resource arithmetic/load plans live in
//! `original_mtp_loader`. This leaf does not substitute host metadata for those
//! owners. In particular, there is no successful load/bind constructor here.
//! The RT file loader, borrowed ModelGeometry/SessionState, current CUDA device
//! affinity, native head and verify-window linkage must be supplied together by
//! the real model owner before this outer actor can become operational.
//!
//! Original upstream d9ab8435f654c368c586340d490915f6addf56a3:
//! - include/strata/core/mtp.hpp SHA256
//!   6240600a0620805774473bfbec9cc1cf6071dd2fa4aaccfb8fb8d15c6351fc69
//! - src/core/mtp.cpp SHA256
//!   71d8a93f6edc18916a5df9954cba372833f3cfd4efd952e2aedaed089a8d3fb4
//!
//! Header defaults/setters/first_needed; cpp load:143+, bind:380+, destructor:
//! 102..128, sampling:367..378, kv_restore:677+, prefill:688+, draft:769+.
//! No C++ arithmetic, CUDA operation, tensor lookup or output is approximated.
//! This is not a numerical, serving or device-completion certificate.

use crate::Context;

/// Original `load` default. It becomes an effective window only after actual
/// geometry/KV admission; storing this number does not select a ring.
pub(crate) const DEFAULT_WINDOW: i64 = 32768;
pub(crate) const DEFAULT_MAX_DRAFTS: i32 = 1 << 30;
pub(crate) const VERIFY_MAX_T: i32 = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ActorOperation {
    Load,
    Bind,
    BindBytes,
    Prefill,
    Draft,
    DraftFirst,
    KvRestore,
    KvState,
    Tensor,
    Idle,
    Device,
    Sampling,
    History,
}

/// All are missing *actual owners/links*, not caller-selected policy switches.
/// Context alone does not provide ModelGeometry, SessionState or a current
/// CUDA device ordinal. No safe constructor below accepts raw pointers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MissingActorLink {
    RtSourceAndLoader,
    ModelGeometryAndSession,
    DeviceAffinity,
    LoadedKvAndStream,
    WeightTableNativeHeadAndVerifyWindow,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ActorRefusal {
    Unselected {
        operation: ActorOperation,
        missing: MissingActorLink,
    },
    MaxTOutOfRange,
    PositionOverflow,
}

type ActorResult<T> = std::result::Result<T, ActorRefusal>;

/// Literal host settings. Setters intentionally do not clamp negatives, reset
/// graph caches, clear KV, change coupled setup or infer prompt length from T.
/// The successful model owner may use this value alongside its genuine drafter.
pub(crate) struct DraftSettings {
    prompt_len: i64,
    max_drafts: i32,
}

impl Default for DraftSettings {
    fn default() -> Self {
        Self {
            prompt_len: 0,
            max_drafts: DEFAULT_MAX_DRAFTS,
        }
    }
}

impl DraftSettings {
    pub(crate) fn set_prompt_len(&mut self, n: i64) {
        self.prompt_len = n;
    }
    pub(crate) fn set_max_drafts(&mut self, k: i32) {
        self.max_drafts = k;
    }
    pub(crate) fn prompt_len(&self) -> i64 {
        self.prompt_len
    }
    pub(crate) fn max_drafts(&self) -> i32 {
        self.max_drafts
    }

    /// Pure scheduling arithmetic only. `effective_window` must be taken from
    /// the actual admitted KV owner, never this module's default request value.
    /// The possibly negative result is literal Original behavior, not clamped.
    pub(crate) fn first_needed(&self, effective_window: i64) -> ActorResult<i64> {
        if effective_window <= 0 || self.prompt_len <= 0 {
            return Ok(0);
        }
        self.prompt_len
            .checked_sub(effective_window)
            .and_then(|n| n.checked_sub(64))
            .ok_or(ActorRefusal::PositionOverflow)
    }

    /// Original always executes the first draft. This bound applies ONLY to
    /// continuation j>=1; it must not suppress draft0 when max_drafts<=0.
    pub(crate) fn continuation_end(&self, loaded_max_t: i32) -> ActorResult<i32> {
        validate_max_t(loaded_max_t)?;
        Ok((loaded_max_t - 1).min(self.max_drafts))
    }
}

pub(crate) fn validate_max_t(max_t: i32) -> ActorResult<()> {
    if (1..=VERIFY_MAX_T).contains(&max_t) {
        Ok(())
    } else {
        Err(ActorRefusal::MaxTOutOfRange)
    }
}

/// A noncopy, actor-local host shell, NOT a loaded MtpDrafter. Retaining a
/// genuine Context reference when supplied preserves its lifetime but grants
/// neither CUDA-device affinity nor SessionState/KV authority. There is no
/// attach/mark-loaded setter, no copied graph handle and no synthetic snapshot.
pub(crate) struct OriginalMtpActor<'ctx> {
    context: Option<&'ctx Context<'ctx>>,
    settings: DraftSettings,
}

impl<'ctx> OriginalMtpActor<'ctx> {
    pub(crate) fn new() -> Self {
        Self {
            context: None,
            settings: DraftSettings::default(),
        }
    }

    pub(crate) fn with_context(context: &'ctx Context<'ctx>) -> Self {
        Self {
            context: Some(context),
            settings: DraftSettings::default(),
        }
    }

    pub(crate) fn settings(&self) -> &DraftSettings {
        &self.settings
    }
    pub(crate) fn settings_mut(&mut self) -> &mut DraftSettings {
        &mut self.settings
    }

    /// Identity inquiry only; never a health/finite/completion certificate.
    pub(crate) fn has_context(&self, context: &Context<'_>) -> bool {
        self.context
            .is_some_and(|actual| std::ptr::eq(actual, context))
    }

    /// No operation is runnable merely because host settings or Context exist.
    /// In particular Idle refuses: this leaf cannot claim an existing private
    /// stream has drained. C++ default idle succeeds only because cs_ is null;
    /// the real loaded actor must synchronize its actual capture stream.
    pub(crate) fn select(&self, operation: ActorOperation) -> ActorResult<()> {
        let missing = match operation {
            ActorOperation::Load => MissingActorLink::RtSourceAndLoader,
            ActorOperation::Device => MissingActorLink::DeviceAffinity,
            ActorOperation::Bind | ActorOperation::BindBytes => {
                MissingActorLink::WeightTableNativeHeadAndVerifyWindow
            }
            ActorOperation::Tensor => MissingActorLink::RtSourceAndLoader,
            ActorOperation::Sampling | ActorOperation::History => {
                MissingActorLink::WeightTableNativeHeadAndVerifyWindow
            }
            ActorOperation::Prefill | ActorOperation::Draft | ActorOperation::DraftFirst => {
                MissingActorLink::ModelGeometryAndSession
            }
            ActorOperation::KvRestore | ActorOperation::KvState | ActorOperation::Idle => {
                MissingActorLink::LoadedKvAndStream
            }
        };
        Err(ActorRefusal::Unselected { operation, missing })
    }
}

/// Exact destructor slots, in order, for the eventual real resource container.
/// This iterator is a release *plan*, not execution or unknown-DMA cleanup.
/// Actual Rust owners must retain resources when stream completion is uncertain.
/// Scratch aliases must never become independent frees. C++ has no reset()
/// method: conversation resume uses kv_restore on the retained actual state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReleaseSlot {
    DrainCaptureStream,
    PrefillGraphs,
    PrefillDeviceGraphs,
    PrefillDeviceRecords,
    RoundGraphs,
    StepGraphs,
    CoupledRoundGraphs,
    CoupledStepGraphs,
    CoupledParams,
    CoupledRing,
    CoupledInverse,
    CoupledScratch,
    MappedCoupledParams,
    MappedCoupledHistory,
    CaptureStream,
    DenseBank,
    ExpertBank,
    KvStateArena,
    ScratchArena,
    HeadLogits,
    SubsetHead,
    SubsetVocabulary,
    MappedTokens,
    MappedSteps,
    MappedPositions,
    MappedSelectedRow,
    MappedDraftOutput,
    MappedProbabilities,
}

pub(crate) const RELEASE_SLOTS: [ReleaseSlot; 28] = [
    ReleaseSlot::DrainCaptureStream,
    ReleaseSlot::PrefillGraphs,
    ReleaseSlot::PrefillDeviceGraphs,
    ReleaseSlot::PrefillDeviceRecords,
    ReleaseSlot::RoundGraphs,
    ReleaseSlot::StepGraphs,
    ReleaseSlot::CoupledRoundGraphs,
    ReleaseSlot::CoupledStepGraphs,
    ReleaseSlot::CoupledParams,
    ReleaseSlot::CoupledRing,
    ReleaseSlot::CoupledInverse,
    ReleaseSlot::CoupledScratch,
    ReleaseSlot::MappedCoupledParams,
    ReleaseSlot::MappedCoupledHistory,
    ReleaseSlot::CaptureStream,
    ReleaseSlot::DenseBank,
    ReleaseSlot::ExpertBank,
    ReleaseSlot::KvStateArena,
    ReleaseSlot::ScratchArena,
    ReleaseSlot::HeadLogits,
    ReleaseSlot::SubsetHead,
    ReleaseSlot::SubsetVocabulary,
    ReleaseSlot::MappedTokens,
    ReleaseSlot::MappedSteps,
    ReleaseSlot::MappedPositions,
    ReleaseSlot::MappedSelectedRow,
    ReleaseSlot::MappedDraftOutput,
    ReleaseSlot::MappedProbabilities,
];
