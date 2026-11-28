//! Original generate.cpp serve verification loop. The engine adapter owns all
//! actual target/draft capabilities; scheduling metadata never certifies math.
use super::contract::{Error, Result};
use super::original_spec_adaptive::{AdaptiveConfig, AdaptivePolicy, Choice, DraftPlan, Offer, Origin, SpecStats};
use super::original_spec_draft::{DraftBatch, DraftPreparation, DraftSampling, OriginalDraftEngine, VerifiedWindow};
use super::original_spec_policy::{DraftPolicy, MAX_T};
use super::original_spec_suffix::SuffixDrafter;
use super::token_memo::PrefixMemo;
use std::rc::Rc;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum SpecError {
    Cancelled,
    Forward(Error),
}
type SpecResult<T> = std::result::Result<T, SpecError>;

/// Root's sole actual session/executor implementation supplies these receipts.
/// No implementation accepts arbitrary floats/position-only checkpoints.
/// Verification must process every actual row/head/state and preserve row T's
/// real residual even when that suffix is rejected; commit keeps exactly n
/// input rows. A sampled pick is verified by equality, exactly like a greedy
/// pick: the sampler owns the real Philox/penalty chain (not this controller).
pub(crate) trait OriginalSpecEngine: OriginalDraftEngine<Self::Verified> {
    type Verified;
    type TargetCheckpoint;
    type DraftCheckpoint;
    fn validate_current(&self, consumed: &[i32], input: i32, position: i64) -> Result<()>;
    fn checkpoint_target(&self) -> Result<Self::TargetCheckpoint>;
    fn checkpoint_draft(&self) -> Result<Self::DraftCheckpoint>;
    fn restore_target(&mut self, checkpoint: &Self::TargetCheckpoint) -> Result<()>;
    fn restore_draft(&mut self, checkpoint: &Self::DraftCheckpoint) -> Result<()>;
    /// Applies genuinely completed adaptive transfers before verification;
    /// does not infer residency from pending copy submission.
    fn apply_pending(&mut self) -> Result<()>;
    /// Stages literal per-row penalty histories, then all actual verify rows.
    fn verify(&mut self, position: i64, inputs: &[i32], consumed: &[i32]) -> Result<Self::Verified>;
    fn validate_verified(&self, verified: &Self::Verified, position: i64, inputs: &[i32]) -> Result<()>;
    fn outputs<'a>(&self, verified: &'a Self::Verified) -> &'a [i32];
    /// Real verified-prefix replay/publication; no position-only truncation.
    fn commit_verified(&mut self, verified: &mut Self::Verified, input_rows: usize) -> Result<()>;
    fn drain_verified(&mut self, verified: Self::Verified) -> Result<()>;
    /// Take back the physical effects of a window that was drained without a commit (and whose checkpoints were
    /// restored), so that `verify` accepts the same position again. Nothing outstanding is not an error. Only the NaN
    /// guard's retry calls it.
    fn discard_window(&mut self) -> Result<()>;
    /// Starts host adaptive work beside commit/draft at actual completed-round
    /// cadence. Return a real pending owner even for an empty/no-work round.
    type AdaptiveWork;
    fn begin_adaptation(&mut self, next_round: u64) -> Result<Self::AdaptiveWork>;
    fn join_adaptation(&mut self, work: Self::AdaptiveWork) -> Result<()>;
    fn wait_commit(&mut self) -> Result<()>;
}

/// Upstream's NaN guard with self-healing (`STRATA_NAN_GUARD`, f332a855 / 894f133b): how many times a verify window
/// whose logits or stage outputs are not finite (`Error::NonFinite`) is run again from its round's checkpoint before
/// the request fails. Upstream ends the request and lets its gateway send it again from token 0; here the window
/// itself is repeated, which costs one window and keeps the request. `LELEKA_ORIGINAL_SERVE_NAN_GUARD=on|off` (a
/// profile `engine_env` key), `..._NAN_GUARD_RETRIES=N` (default 2), `..._NAN_INJECT=n[xK]` (debug: the n-th checked
/// window reads as non-finite K times, default 1, to exercise the path).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct NanGuard {
    pub(crate) retries: u32,
    inject_at: u64,
    inject_times: u32,
}
/// How wide the speculative windows are: the verify window and the cap of the MTP chain (0 means the verify width).
#[derive(Clone, Copy)]
pub(crate) struct SpecWindow {
    pub(crate) max_t: usize,
    pub(crate) mtp_max_t: usize,
}
/// A window that failed to verify: the error and the restart attempt counter that a restart advances.
struct WindowFailure<'a> {
    error: Error,
    attempt: &'a mut u32,
}
/// The context a speculative run is bound by: the request ceiling (`--max-context`) and the serving cells of the
/// model binding it runs over (the bound of every cell position).
#[derive(Clone, Copy, Debug)]
pub(crate) struct SpecContext {
    pub(crate) max_context: i64,
    pub(crate) serving_cells: i64,
}
impl SpecContext {
    pub(crate) const fn new(max_context: i64, serving_cells: u64) -> Self {
        Self { max_context, serving_cells: serving_cells as i64 }
    }
    /// The request ceiling is at least one cell and no larger than the serving cells.
    pub(crate) const fn is_servable(&self) -> bool {
        self.max_context >= 1 && self.max_context <= self.serving_cells
    }
    /// The context of an unconfigured process: the 262144 trained cells.
    #[cfg(test)]
    pub(crate) const fn trained(max_context: i64) -> Self {
        Self::new(max_context, 262_144)
    }
}
pub(crate) struct SpecConfig {
    max_t: usize,
    mtp_t: usize,
    max_context: i64,
    serving_cells: i64,
    vocabulary: u32,
    suffix_min_match: usize,
    coupled: bool,
    /// `LELEKA_SPEC_ADAPTIVE`: the adaptive window policy replaces the fixed `mtp_t` / min_p / DraftPolicy choice.
    adaptive: Option<AdaptiveConfig>,
    /// See [`NanGuard`]; off unless the caller asks (the controller's own tests rely on the first failure aborting).
    nan_guard: NanGuard,
    /// `LELEKA_SPEC_TRACE`: the round trace lines; `LELEKA_SPEC_STATS`: the request stats line.
    trace_rounds: bool,
    trace_stats: bool,
    /// `LELEKA_SUFFIX_RESET`: the prompt-lookup table is cleared sparsely (default) or in full.
    suffix_sparse_reset: bool,
}
struct Request {
    consumed: Vec<i32>,
    input: i32,
    position: i64,
    first_window: bool,
    produced: usize,
    max_new: usize,
    min_p: f32,
    eos: Vec<i32>,
    drafts: DraftBatch,
    pending_draft: bool,
    finished: bool,
    /// The part of `consumed` the draft stage already range-checked (`consumed` only grows within a request; see
    /// `token_memo`).
    vetted: PrefixMemo,
}
pub(crate) struct OriginalSpecController {
    config: SpecConfig,
    policy: DraftPolicy,
    suffix: SuffixDrafter,
    request: Option<Request>,
    rounds: u64,
    failed: bool,
    owner: Rc<()>,
    /// Draft the window after the LAST round too (generate.cpp skips it on EOS/length), so the draft ring stands at
    /// the session's position when the request ends and a checkpoint of both can be taken there. Off unless the
    /// caller asks, per request.
    final_draft: bool,
    adaptive: Option<AdaptivePolicy>,
    plan: Option<DraftPlan>,
    stats: SpecStats,
    /// The last draft stage ran a chain shortened by the context's end: the next stage restores the full chain in the
    /// engine's plan.
    chain_clamped: bool,
    /// Verify windows checked by the NaN guard so far (the injection counts them).
    windows_checked: u64,
}
/// Holds the authentic complete verification receipt until MTP catch-up has
/// consumed all T residuals. It cannot be cloned or used as a state checkpoint.
/// The caller emits only tokens() AFTER verify_commit returned successfully.
pub(crate) struct CommittedRound<V, A> {
    verified: V,
    outputs: [i32; MAX_T],
    emitted: usize,
    t: usize,
    accepted: usize,
    position: i64,
    from_lookup: bool,
    matched: usize,
    timed: bool,
    eos: bool,
    choice: Option<Choice>,
    next_position: i64,
    round_number: u64,
    work: Option<A>,
    owner: Rc<()>,
    bookkeeping_error: Option<Error>,
}

#[cfg(test)]
mod tests;

mod finish_round_steps;
use finish_round_steps::{RoundFacts, combine_round};
mod original_spec_controller_finish;
mod round_steps;
mod trace_enabled;
