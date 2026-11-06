//! Literal host draft loop from core/mtp.cpp778–847. One actual completion per
//! predicted step; min_p stops future graph launches, never fabricates drafts.
use super::full_round::OriginalMtpDraftProgram;
use super::*;
use crate::{NativeHeadSelection, OriginalGpuEvent, OriginalGraphKey, OriginalGraphRegistry, OriginalVerifyWindow};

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

#[path = "mtp_original_full_drafter/impl_completedoriginalmtpdraft.rs"]
mod impl_completedoriginalmtpdraft;
#[path = "mtp_original_full_drafter/impl_drop_for_originalmtpdrafter.rs"]
mod impl_drop_for_originalmtpdrafter;
#[path = "mtp_original_full_drafter/impl_originalmtpdrafter.rs"]
mod impl_originalmtpdrafter;
