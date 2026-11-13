//! Groups of cohesive plain-data fields of `OriginalServeStack`, moved out of it by STRA-338 (size). None owns a
//! device resource; each is declared at the position of its first member, so the stack's drop order is unchanged.

use super::{
    Error, ExpertBlobSizes, LoanTier, OriginalMtpFullPolicy, OriginalMtpScalarPolicy, OriginalServeSettings,
    OriginalSpecController, OriginalVerifyExpertFormats, PrefillLayoutOptions, ResidencyState, RopeConstants,
    SeedReport, TtftMarks,
};

/// The per-request state the last request left behind; every field starts empty.
#[derive(Default)]
pub(super) struct RequestState {
    /// The tokens the session holds at the end of a decode that left it settled with the draft ring in step
    /// (`TailMode::Reply`).
    pub(super) tail_consumed: Option<Vec<i32>>,
    /// Prompt tokens the last request did not read again.
    pub(super) reused: usize,
    /// Where the conversation cache placed the last request (`reused`, or the re-read checkpoint's length).
    pub(super) resume_point: usize,
    /// Why the stack can serve no more (a lost physical owner); `None` while healthy.
    pub(super) broken: Option<Error>,
    /// The last request's prompt-routing seed (`LELEKA_ORIGINAL_SERVE_SEED`), if one was made.
    pub(super) seed_report: Option<SeedReport>,
    /// The prompt counts of the last seed (kept for the `LELEKA_SEED_TRACE` coverage line).
    pub(super) seed_counts: Option<Vec<f32>>,
    /// Lent-slot refill copies are queued and not yet waited (`LELEKA_REFILL_DEFER`): the decode phase waits before any
    /// window reads the cache; every other user of the cache waits inside its own entry points.
    pub(super) refill_pending: bool,
    /// The lent slots still have to be refilled: the decode phase queues the copies right after its host-side intake
    /// uploads (so they overlap the graph capture instead of queueing small uploads behind 1.4 GB of DMA).
    pub(super) refill_due: bool,
    /// Wall-clock milliseconds of the last request's prompt and decode phases (operator measurements).
    pub(super) timing: (f64, f64),
    /// Milliseconds since the request entered `serve` at which each stage of the time to first token ended
    /// (`ttft_marks`).
    pub(super) marks: TtftMarks,
}

/// The settings, constants and window policies the stack was opened with.
pub(super) struct ServePolicy {
    pub(super) settings: OriginalServeSettings,
    pub(super) max_cells: usize,
    pub(super) rope: RopeConstants,
    pub(super) blobs: ExpertBlobSizes,
    pub(super) formats: OriginalVerifyExpertFormats,
    pub(super) full_policy: OriginalMtpFullPolicy,
    pub(super) scalar_policy: OriginalMtpScalarPolicy,
    pub(super) controller: OriginalSpecController,
    /// Window policies other than the live one (`LELEKA_SPEC_ARMS`), parked with their controllers (each keeps its
    /// learned state across requests), and the live one's label. The verifier is built for `verifier_max_t`, the
    /// widest arm.
    pub(super) parked: Vec<(String, OriginalServeSettings, OriginalSpecController)>,
    pub(super) arm_label: String,
    pub(super) arm_order: Vec<String>,
    pub(super) verifier_max_t: usize,
}

/// The prompt layout, the loan ladder of the VRAM expert tier and what survives requests (`expert_cache` itself stays
/// a field of the stack: it owns device memory).
pub(super) struct TierState {
    pub(super) layout: PrefillLayoutOptions,
    /// The slots the prompt path borrows per chunk, the adaptive counts that survive requests.
    pub(super) loan: Option<usize>,
    /// Smaller loans for smaller chunks, ascending by rows (empty unless `LELEKA_PREFILL_LOAN_TIERS=1`: only `loan`):
    /// a chunk of at most `rows` rows borrows `slots` slots instead of the full loan, so a request that reads a few
    /// hundred tokens refills a few hundred slots, not the 1.9 GB of an 8192-row arena.
    pub(super) loan_tiers: Vec<LoanTier>,
    pub(super) residency: ResidencyState,
    /// The (layer, expert) pairs the tier held right after the profile fill (`reset_expert_tier`).
    pub(super) initial_owners: Vec<Option<(usize, usize)>>,
}

impl TierState {
    /// The prompt layout with the tier's loan ladder and its persistent counts.
    pub(super) fn new(
        layout: PrefillLayoutOptions,
        loan: Option<usize>,
        loan_tiers: Vec<LoanTier>,
        residency: ResidencyState,
        initial_owners: Vec<Option<(usize, usize)>>,
    ) -> Self {
        Self { layout, loan, loan_tiers, residency, initial_owners }
    }
}
