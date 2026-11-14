//! Remaining public MtpDrafter lifecycle from core/mtp.cpp608..850.
//!
//! Register ONLY as a private child of mtp_original_full_drafter. That placement
//! permits access to the real drafter/scalar/ring ancestors, without exposing
//! their physical addresses or inventing a loaded actor. Numerical graph bodies,
//! loader, settings, sampler and SessionState are existing owners.
//!
//! PrefillPlan below is scheduling/records data, NEVER a KV completion. Existing
//! scalar::record is separately callable, but has documented transport gaps: it
//! returns early for all-skipped groups, preallocates records to prompt_cap, and
//! restores/materializes canonical snapshots. This file does not relabel those
//! differences as literal public prefill parity.
use super::{
    CompletedOriginalMtpDraft, Error, FM, HOST_OFFSETS, MTP_ORIGINAL_MAX_CELLS, MTP_ORIGINAL_WINDOW, MtpInt8Snapshot,
    MtpOriginalInt8, MtpOriginalRingResources, OriginalDeviceResidual, OriginalMtpDrafter, PAGE_BYTES, Rc, Result,
    combine,
};
use crate::original_mtp_actor::DraftSettings;

const PUBLIC_HEADS: usize = 24;
const PUBLIC_RESIDUAL_BYTES: usize = 4 * 2560 * 4;
const PUBLIC_RECORD_WORDS: usize = 1 + 4 + PUBLIC_HEADS;

/// The Original static environment-presence decision is supplied explicitly by
/// the model's startup parser. No environment lookup or mode inference here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OriginalMtpPrefillSync {
    Once,
    PerGroup,
}

/// These operations grant no readiness or source authority. The binding must
/// use this plan's retained real residual and existing scalar capture resources.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OriginalMtpPrefillAction {
    EnsureDeviceRecords { words: usize },
    UploadAllRecords,
    SkippedGroup { row: usize, rows: usize },
    Capture { rows: usize, device_inputs: bool },
    WriteMappedRecords { row: usize, rows: usize },
    CopyTokens { source_word: usize, words: usize },
    CopySteps { source_word: usize, words: usize },
    CopyPositions { source_word: usize, words: usize },
    CopyResidual { source_byte: usize, bytes: usize },
    Launch { rows: usize, device_inputs: bool },
    Synchronize,
}

/// Affine input borrow retained through the complete host schedule. No arbitrary
/// DeviceBuffer or host F32 slice can be substituted for the actual prompt R.
/// What a public prefill is planned from: the prompt residual, its tokens, the first cell and the sync mode.
#[derive(Clone, Copy)]
pub(crate) struct OriginalMtpPrefillRequest<'source, 'arena, 'loan, 'ctx> {
    pub(crate) residual: Option<&'source OriginalDeviceResidual<'arena, 'loan, 'ctx>>,
    pub(crate) tokens: &'source [i32],
    pub(crate) cell0: usize,
    pub(crate) sync: OriginalMtpPrefillSync,
}
pub(crate) struct OriginalMtpPrefillPlan<'source, 'arena, 'loan, 'ctx> {
    residual: Option<&'source OriginalDeviceResidual<'arena, 'loan, 'ctx>>,
    tokens: &'source [i32],
    records: Vec<u8>,
    cell0: usize,
    first_needed: i64,
    max_t: usize,
    sync: OriginalMtpPrefillSync,
}

pub(crate) struct OriginalMtpPrefillActions<'plan, 'source, 'arena, 'loan, 'ctx> {
    plan: &'plan OriginalMtpPrefillPlan<'source, 'arena, 'loan, 'ctx>,
    row: usize,
    stage: u8,
    initial: u8,
    final_sync: bool,
}

/// Range and wrapping copies are derived only from the admitted actual ring.
/// PRIVATE fields deliberately prevent externally manufactured resume plans.
struct OriginalMtpResumePlan {
    begin: usize,
    end: usize,
    slots: usize,
}

#[path = "original_mtp_round_lifecycle/original_mtp_prefill_plan.rs"]
mod original_mtp_prefill_plan;
#[allow(unused_imports)]
use original_mtp_prefill_plan::public_step;
#[path = "original_mtp_round_lifecycle/original_mtp_drafter.rs"]
mod original_mtp_drafter;
#[path = "original_mtp_round_lifecycle/public_draft_output_copy.rs"]
mod public_draft_output_copy;
