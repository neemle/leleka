//! Concrete `OriginalSpecEngine` / `OriginalDraftEngine` / `OriginalFirstDraftEngine`
//! for the Original serve loop. The engine owns only the literal protocol
//! discipline of generate.cpp's serve loop (window lifetime, commit-before-draft,
//! both checkpoint restorations, async commit event, adaptive work pairing,
//! one-shot MTP completion cached for the controller's seed/chain callbacks). All
//! numerics and every physical owner live behind `OriginalServePort`, whose
//! implementation must bind the genuine verifier window, session publication and
//! `OriginalMtpDrafter::draft_from_verifier` owners. No default port exists:
//! a missing owner is `Error::Unsupported`, never a synthesized result.
use super::contract::{Error, Result};
use super::original_spec_adaptive::AdaptiveConfig;
use super::original_spec_controller::{
    NanGuard, OriginalSpecController, OriginalSpecEngine, SpecConfig, SpecContext, SpecError, SpecWindow,
};
#[cfg(test)]
use super::original_spec_draft::OriginalFirstDraftEngine;
use super::original_spec_draft::{DraftPick, OriginalDraftEngine, TargetSeedRow};
use super::original_spec_policy::MAX_T;
use crate::settings::EnvSource;
use std::rc::Rc;

/// One completed one-shot MTP draft (all-T residual catch-up, ring/full seed and
/// chain), exactly the picks `MtpDrafter::draft` would produce.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct DraftCompletion {
    pub(crate) ids: Vec<i32>,
    pub(crate) probabilities: Vec<f32>,
    /// Cell of the seed (`p + accepted_row`); the chain continues at `first_cell + j`.
    pub(crate) first_cell: i64,
    pub(crate) accepted_row: usize,
}

/// The chain length cap and the confidence floor of one draft stage.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DraftLimits {
    pub(crate) max_drafts: usize,
    pub(crate) min_p: f32,
}

/// The committed verifier window a draft follows: where it starts, the accepted row and the verified outputs.
pub(crate) struct CommittedWindow<'a, Window> {
    pub(crate) window: &'a Window,
    pub(crate) position: i64,
    pub(crate) accepted_row: usize,
    pub(crate) outputs: &'a [i32],
}

/// The retained prefill seed of the CLI's first draft: the cell and token the draft starts from, for the seed type
/// the port retains.
#[cfg(test)]
pub(crate) struct FirstDraftSeed<'a, Seed> {
    pub(crate) seed: std::marker::PhantomData<&'a Seed>,
    pub(crate) cell: i64,
    pub(crate) token: i32,
}

/// The genuine physical owners behind the serve loop. Every method that touches
/// the GPU or a session must complete (or fence) its real commands before
/// returning an error, and a failed restore must poison the owner it touched.
pub(crate) trait OriginalServePort {
    /// A completed `Verifier::run` window retaining ALL T residual rows and head
    /// rows (never a capture-only graph), plus the committed-prefix evidence.
    type Window;
    /// Seed for the CLI draft_first entry (current committed residual).
    type Seed;
    type TargetCheckpoint;
    type DraftCheckpoint;
    type Adaptive;
    /// The committed target prefix is exactly `consumed + input` at `position`.
    fn validate_current(&self, consumed: &[i32], input: i32, position: i64) -> Result<()>;
    /// Reads session state: the engine has already waited the commit event.
    fn checkpoint_target(&self) -> Result<Self::TargetCheckpoint>;
    fn checkpoint_draft(&self) -> Result<Self::DraftCheckpoint>;
    fn restore_target(&mut self, checkpoint: &Self::TargetCheckpoint) -> Result<()>;
    fn restore_draft(&mut self, checkpoint: &Self::DraftCheckpoint) -> Result<()>;
    fn apply_pending(&mut self) -> Result<()>;
    /// Stage the literal per-row penalty histories (sampler counter is the cell,
    /// preserved across rollback) and run the genuine verifier window.
    fn run_window(&mut self, position: i64, inputs: &[i32], consumed: &[i32]) -> Result<Self::Window>;
    fn validate_window(&self, window: &Self::Window, position: i64, inputs: &[i32]) -> Result<()>;
    fn window_outputs<'a>(&self, window: &'a Self::Window) -> &'a [i32];
    /// Enqueue the asynchronous commit of the first `keep` input rows (replays the
    /// accepted prefix, publishes QSA/PLE/GDN state). The completion event is
    /// observed only by `wait_commit`.
    fn commit_window(&mut self, window: &mut Self::Window, keep: usize) -> Result<()>;
    /// Wait the commit event and publish the session. Idempotent when nothing is pending.
    fn wait_commit(&mut self) -> Result<()>;
    fn drain_window(&mut self, window: Self::Window) -> Result<()>;
    /// Take back the physical effects of a window nothing was committed for (it was drained, both checkpoints
    /// restored): afterwards
    /// `run_window` can stage rows at the same position again. Nothing outstanding is not an error. The NaN guard's
    /// retry needs it.
    fn discard_window(&mut self) -> Result<()>;
    fn begin_adaptation(&mut self, next_round: u64) -> Result<Self::Adaptive>;
    fn join_adaptation(&mut self, work: Self::Adaptive) -> Result<()>;
    /// Stage the coupled draft sampler's history (`set_draft_history`).
    fn stage_draft_history(&mut self, consumed: &[i32], next: i32) -> Result<()>;
    /// Literal `draft_from_verifier`: needs the committed window (commit already
    /// enqueued, event dependency honored by the owner) and all T real rows.
    fn draft_committed(
        &mut self,
        committed: CommittedWindow<'_, Self::Window>,
        limits: DraftLimits,
        coupled: bool,
    ) -> Result<DraftCompletion>;
    fn drain_draft(&mut self) -> Result<()>;
    #[cfg(test)]
    fn draft_first(
        &mut self,
        first: FirstDraftSeed<'_, Self::Seed>,
        limits: DraftLimits,
        coupled: bool,
    ) -> Result<DraftCompletion>;
    #[cfg(test)]
    fn drain_first(&mut self) -> Result<()>;
}

/// The window receipt handed to the controller. It owns the port's window and
/// the host copies the controller needs; only this engine can drain it.
pub(crate) struct ServedWindow<W> {
    window: W,
    owner: Rc<()>,
    serial: u64,
    position: i64,
    inputs: [i32; MAX_T],
    outputs: [i32; MAX_T],
    t: usize,
    committed: Option<usize>,
}

enum DraftStage {
    Idle,
    Replayed { serial: u64 },
    Seeded { completion: DraftCompletion, next: usize },
}
enum FirstStage {
    Idle,
    #[cfg(test)]
    Seeded {
        completion: DraftCompletion,
        next: usize,
        cell: i64,
    },
}

pub(crate) struct OriginalServeEngine<P: OriginalServePort> {
    port: P,
    owner: Rc<()>,
    vocabulary: u32,
    max_t: usize,
    max_drafts: usize,
    min_p: f32,
    /// The chain length of the NEXT draft stage (<= `max_drafts`, the cap); equal to the cap unless an adaptive plan
    /// lowers it.
    plan_drafts: usize,
    serial: u64,
    live_windows: usize,
    commit_pending: bool,
    adaptive_pending: bool,
    history_staged: Option<u64>,
    draft: DraftStage,
    first: FirstStage,
    poisoned: bool,
}

/// Whether the adaptive speculative window is the default of the serve stack.
pub(crate) const ADAPTIVE_DEFAULT: bool = true;

/// Original `generate` serve settings for mode17: `--spec 4` verify width, prompt lookup on
/// (`--suffix-draft 3`), which makes the MTP keep 4-wide windows (`mtp_max_t = spec`) and the
/// verifier take windows up to `spec + 2` (`kVerifyMaxT` 8), coupled draft sampling per env.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct OriginalServeSettings {
    pub(crate) max_t: usize,
    pub(crate) mtp_max_t: usize,
    pub(crate) max_context: i64,
    /// The serving cells of the model binding the settings are made for (the bound of every cell position).
    pub(crate) serving_cells: i64,
    pub(crate) vocabulary: u32,
    pub(crate) suffix_min_match: usize,
    pub(crate) coupled: bool,
    /// `LELEKA_SPEC_ADAPTIVE`: the adaptive window policy (`original_spec_adaptive.rs`).
    pub(crate) adaptive: Option<AdaptiveConfig>,
    /// Re-run a verify window with non-finite output from its round's checkpoint (`NanGuard`); off in mode17 itself.
    pub(crate) nan_guard: NanGuard,
    /// `LELEKA_SPEC_TRACE` and `LELEKA_SPEC_STATS`: the operator lines of the controller (round trace, request stats).
    pub(crate) trace_rounds: bool,
    pub(crate) trace_stats: bool,
    /// `LELEKA_SUFFIX_RESET` (default sparse): how the prompt-lookup table is cleared between requests.
    pub(crate) suffix_sparse_reset: bool,
    /// An arm's own `spec_min_p` for the requests it serves (`fixed4@0`), overriding the harness default; `None` = the
    /// harness's.
    pub(crate) request_min_p: Option<f32>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ServeStop {
    Eos,
    Length,
    Context,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct ServeOutcome {
    pub(crate) stop: ServeStop,
    pub(crate) produced: usize,
    pub(crate) rounds: usize,
}

/// Bring-up diagnostic: logs every port call and its outcome. Remove together with the DBG lines.
pub(crate) struct TracePort<P>(pub P);

#[cfg(test)]
mod env_tests;
#[cfg(test)]
mod tests;

mod draft_completion;
mod round_tally;
pub(crate) use round_tally::{ServeCallbacks, SpeculativeRequest, serve_request};
