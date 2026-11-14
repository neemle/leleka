//! Literal host draft loop from core/mtp.cpp778–847. One actual completion per
//! predicted step; min_p stops future graph launches, never fabricates drafts.
use super::full_round::{DirectVerifierRows, OriginalMtpDraftProgram};
use super::{
    Context, DraftKvOutcome, DraftKvPolicy, Error, FM, HOST_OFFSETS, MTP_ORIGINAL_MAX_CELLS, MTP_ORIGINAL_WINDOW,
    MtpInt8OwnerId, MtpInt8Snapshot, MtpOriginalInt8, MtpOriginalRingResources, OriginalDeviceResidual,
    OriginalGpuStream, OriginalMtpFullForward, OriginalMtpFullPolicy, OriginalMtpGrVariant, OriginalMtpScalarPrefill,
    OriginalMtpStepOutput, PAGE_BYTES, PrefillRows, Rc, RecordRun, Result, SamplerParams, ScalarDraftKvSources,
    combine, validate_scalar_prefix,
};
use crate::{
    AcceptedWindow, DraftSampling, DraftTarget, NativeHeadSelection, OriginalGpuEvent, OriginalGraphKey,
    OriginalGraphRegistry, OriginalVerifyWindow, RepeatRowWindow,
};

/// The first graph of a verifier-window draft, enqueued and not yet read back (`launch_from_verifier`): what
/// `finish_from_verifier` needs to complete exactly the draft `draft_from_verifier` would have run.
struct InFlightDraft<'ctx> {
    window: Rc<OriginalVerifyWindow<'ctx>>,
    key: OriginalGraphKey,
    generation: u64,
    a: usize,
    rows: usize,
    first: usize,
    max_drafts: i32,
    min_p: f32,
    coupled: bool,
    policy_key: [u32; 23],
}

/// One draft round asked of the drafter: the verifier window it continues from, how its tokens are chosen and which
/// first graph it launches (a regular round, or the one-row repeat-row first draft; from a direct window or not).
struct DraftRoundRequest<'a, 'ctx> {
    window: AcceptedWindow<'ctx>,
    sampling: DraftSampling<'a>,
    first_rows: Option<usize>,
    is_direct_window: bool,
}

impl<'a, 'ctx> DraftRoundRequest<'a, 'ctx> {
    /// A regular round over a completed verifier window.
    fn accepted(window: AcceptedWindow<'ctx>, sampling: DraftSampling<'a>, is_direct_window: bool) -> Self {
        Self { window, sampling, first_rows: None, is_direct_window }
    }

    /// The first round of the Original repeat-row path: the single-row window repeated for `rows` rows.
    fn repeat_row(window: RepeatRowWindow<'ctx>, sampling: DraftSampling<'a>, is_direct_window: bool) -> Self {
        let RepeatRowWindow { window, selection, rows } = window;
        let window = AcceptedWindow { window, selection, accepted_row: 0 };
        Self { window, sampling, first_rows: Some(rows), is_direct_window }
    }
}

/// How the graph of a launched round is built and admitted: the repeat-row row count, the window mode and whether
/// the round samples with the coupled request.
#[derive(Clone, Copy)]
struct RoundMode {
    first_rows: Option<usize>,
    is_direct_window: bool,
    is_coupled: bool,
}

/// What admission of a round fixes: its row count, the first ring position and the capture key of the policy.
struct AdmittedRound {
    rows: usize,
    first: usize,
    policy_key: [u32; 23],
}

#[path = "original_mtp_round_lifecycle.rs"]
mod round_lifecycle;

pub struct CompletedOriginalMtpDraft<'ctx> {
    snapshot: MtpInt8Snapshot,
    generation: u64,
    window: Rc<OriginalVerifyWindow<'ctx>>,
    ids: [i32; 8],
    probabilities: [f32; 8],
    count: usize,
    first: usize,
    accepted_row: usize,
}
/// Owns actual cached round/step graphs, their stable ABI and the scalar prefix
/// bank. Closure order destroys/drains graphs before any shared physical owner.
pub struct OriginalMtpDrafter<'ctx> {
    full: Option<OriginalMtpFullForward<'ctx>>,
    scalar: Option<OriginalMtpScalarPrefill<'ctx>>,
    graphs: Option<OriginalGraphRegistry<'ctx, OriginalMtpDraftProgram<'ctx>>>,
    stream: Option<OriginalGpuStream<'ctx>>,
    context: &'ctx Context<'ctx>,
    failed: bool,
    max_t: usize,
    graph_metadata: usize,
    direct_window_mode: Option<bool>,
    ring_owner: Option<MtpInt8OwnerId>,
    policy_key: Option<[u32; 23]>,
    in_flight: Option<InFlightDraft<'ctx>>,
}

#[path = "mtp_original_full_drafter/completed_original_mtp_draft.rs"]
mod completed_original_mtp_draft;
#[path = "mtp_original_full_drafter/original_mtp_drafter.rs"]
mod original_mtp_drafter;
#[path = "mtp_original_full_drafter/original_mtp_drafter_from_verifier.rs"]
mod original_mtp_drafter_from_verifier;
