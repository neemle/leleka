//! Adaptive speculative window (flag-gated, `LELEKA_SPEC_ADAPTIVE=on`; design in `docs/adaptive-spec.md`).
//!
//! The Original verifies a fixed window: the MTP chain stops at `--spec-min-p`, the suffix drafter is a yes/no
//! alternative chosen by `DraftPolicy`. This policy instead picks, per round, the number of rows to verify and the
//! draft source by maximising  E[tokens committed by the round] / T(t)  where
//!   * E(t) = 1 + sum_{j<t} prod_{i<=j} a_i  with a_i the CALIBRATED probability that draft i is accepted given that
//!     drafts 1..i-1 were (online estimates, below),
//!   * T(t) the measured round time of a t-row window (windows are separate graphs; unmeasured widths come from a
//!     two-parameter fit through the measured ones).
//! Verification is untouched: whatever the policy picks, the target still checks every row, so the committed tokens are
//! exactly those of any other window (up to the batch-rounding envelope of the verifier itself).
//!
//! Estimators (all decayed counts, no randomness, so a trace is reproducible):
//!   * MTP draft i with own probability p: `a = cell[depth][bucket(p)]`, shrunk toward the depth-independent
//!     `cell[bucket(p)]`, shrunk toward a prior calibrated from the bucket centre; plus a fast scalar logit bias that
//!     tracks the current content (code edit vs prose vs tool-call JSON) with a rate of a few rounds.
//!   * suffix rows: first row and continuation rows by match-length bucket, separately for suffix tokens that AGREE with
//!     the MTP's first draft and for those that do not (the Original only ever used the agreeing ones).
//!   * T(t): decayed mean of (round ms - draft ms) per width, winsorised, blended with a fit `a + c (t-1)` whose slope
//!     is ridge-regularised toward a typical value; the slope is what the expert tier / CPU pool / PCIe state shows up as.
use super::original_spec_policy::MAX_T;

const P_BUCKETS: usize = 8;
const P_EDGES: [f32; P_BUCKETS + 1] = [0.0, 0.25, 0.4, 0.55, 0.7, 0.8, 0.9, 0.95, f32::INFINITY];
/// Acceptance prior of a bucket (slightly under its centre: drafts are a little over-confident).
const P_PRIOR: [f64; P_BUCKETS] = [0.12, 0.28, 0.42, 0.57, 0.70, 0.80, 0.88, 0.95];
const M_BUCKETS: usize = 5;
/// First-row / continuation-row acceptance prior of a suffix match, by match-length bucket (<6, <12, <24, <48, 48+).
const S_FIRST_AGREE: [f64; M_BUCKETS] = [0.75, 0.88, 0.93, 0.96, 0.97];
const S_FIRST_OTHER: [f64; M_BUCKETS] = [0.25, 0.35, 0.45, 0.55, 0.65];
const S_CONT_AGREE: [f64; M_BUCKETS] = [0.88, 0.93, 0.96, 0.97, 0.98];
const S_CONT_OTHER: [f64; M_BUCKETS] = [0.75, 0.85, 0.90, 0.93, 0.95];
/// Upper bound of the chain's confidence floor when the request carries none (`spec_min_p` 0, the product profile). The computed floor (`draft_plan`) is the
/// lower edge of the first probability bucket whose calibrated acceptance clears the bar of a further draft; at 245k context (1.8 ms per verified row, a faster
/// draft round) that bar sits at the acceptance of the 0.7-0.8 bucket, so the floor flips between 0.7 and 0.8 and every flip prunes a tenth of the chain's
/// continuations, drafts that the verify-time choice (calibrated acceptance of the actual row, a better-informed test than one draft's own probability)
/// would have kept. A lower ceiling leaves that choice to `choose`. `LELEKA_SPEC_POLICY=legacy` restores [`FLOOR_CEILING_LEGACY`].
pub(crate) const FLOOR_CEILING: f32 = 0.60;
/// The ceiling the policy shipped with (a request with `spec_min_p` 0 meant 0.9).
pub(crate) const FLOOR_CEILING_LEGACY: f32 = 0.90;
const N0_BUCKET: f64 = 6.0;
const N0_DEPTH: f64 = 10.0;
const N0_SUFFIX: f64 = 4.0;
/// Typical extra cost per verified row as a fraction of the one-row window (docs/roofline.md: chain 8 + 1.6 T ms plus the expert
/// misses; about 0.12-0.2 with a converged tier, more with a cold one). Only the prior of the slope fit.
const PRIOR_SLOPE: f64 = 0.15;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Origin {
    Mtp,
    Suffix,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct AdaptiveConfig {
    /// Widest window (rows) the verifier can run.
    pub(crate) max_t: usize,
    /// Cap of the MTP chain (drafts).
    pub(crate) max_drafts: usize,
    /// Relative advantage a new width needs over the previous round's width.
    pub(crate) margin: f64,
    /// Rounds between exploration probes of an adjacent width (0 = never).
    pub(crate) explore_period: u64,
    /// Chain stop floor bounds. `min_p_hi` is the operator's static value (the policy only lowers it).
    pub(crate) min_p_lo: f32,
    pub(crate) min_p_hi: f32,
    /// Cost of one MTP chain step in ms (the round time contains the chain; it is not a property of the window width).
    pub(crate) draft_step_ms: f64,
    /// Weight of a new round time in the width cost.
    pub(crate) cost_alpha: f64,
    /// Decay applied to a cell on each update.
    pub(crate) decay: f64,
    /// Rate of the fast content bias.
    pub(crate) bias_rate: f64,
    /// Share of a verified row's cost that a DRAFTED row is expected to cost: a draft is produced for `draft_step_ms` and is verified (pays the row slope) only when
    /// the next round chooses it (1.0 = the earlier rule, every produced draft is verified).
    pub(crate) row_q: f64,
    /// The draft floor follows the calibrated acceptance curve continuously (linear between the bucket centres) instead of jumping between the bucket edges.
    pub(crate) smooth_floor: bool,
    /// The draft floor's bar uses the measured token rate of the recent rounds instead of the rate the chosen candidate was predicted to have.
    pub(crate) measured_rate: bool,
}

#[derive(Clone, Copy, Default, Debug)]
struct Cell {
    ok: f64,
    n: f64,
}

/// What the drafters offer this round.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Offer<'a> {
    /// Probabilities of the drafted MTP tokens, in chain order (so `len() + 1` rows are available).
    pub(crate) mtp_probs: &'a [f32],
    /// Suffix continuation tokens available (0 = none), the length of the match behind them, and whether the first of
    /// them equals the MTP's first draft.
    pub(crate) suffix_k: usize,
    pub(crate) suffix_match: usize,
    pub(crate) suffix_agrees: bool,
}

/// The decision of one round and what `observe` needs to learn from it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Choice {
    pub(crate) origin: Origin,
    /// Rows verified (1 = the input token alone).
    pub(crate) t: usize,
    pub(crate) expected: f64,
    pub(crate) rate: f64,
    pub(crate) explored: bool,
    probs: [f32; MAX_T],
    matched: usize,
    agrees: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct DraftPlan {
    pub(crate) max_drafts: usize,
    pub(crate) min_p: f32,
}

#[derive(Clone, Copy, Debug)]
struct Cand {
    origin: Origin,
    t: usize,
    expected: f64,
    rate: f64,
}

#[derive(Clone)]
pub(crate) struct AdaptivePolicy {
    cfg: AdaptiveConfig,
    hi_default: f32,
    mtp_bucket: [Cell; P_BUCKETS],
    mtp_depth: [[Cell; P_BUCKETS]; MAX_T],
    suf_first: [[Cell; M_BUCKETS]; 2],
    suf_cont: [[Cell; M_BUCKETS]; 2],
    bias_mtp: f64,
    bias_suf: [f64; 2],
    cost: [f64; MAX_T + 1],
    cost_n: [f64; MAX_T + 1],
    seen: [u64; MAX_T + 1],
    /// Forgetting sufficient statistics [sum w, sum w x, sum w x^2, sum w y, sum w x y, sum w y/(1+0.3x)] of (t-1, ms).
    fitstat: [f64; 6],
    rounds: u64,
    since_explore: u64,
    last: Option<(Origin, usize)>,
    /// A probe in progress: the width being measured and how many more rounds it runs (a single sample moves a decayed mean too little).
    probe: Option<(usize, u32)>,
    hold_t: f64,
    drafts_ewma: f64,
    survive_ewma: f64,
    rate_ewma: f64,
    /// Decayed tokens and ms of the recent rounds (their ratio is the measured token rate).
    meas_tok: f64,
    meas_ms: f64,
}

/// Counters of what rounds did, kept by the controller for every policy (fixed windows included) and printed per
/// request by `LELEKA_SPEC_STATS=1`.
#[derive(Clone, Debug, Default)]
pub(crate) struct SpecStats {
    pub(crate) rounds: u64,
    pub(crate) tokens: u64,
    pub(crate) lookup_rounds: u64,
    pub(crate) explored: u64,
    pub(crate) by_t: [u64; MAX_T + 1],
    pub(crate) ms_by_t: [f64; MAX_T + 1],
    pub(crate) acc_hist: [u64; MAX_T + 1],
    pub(crate) offered: u64,
    pub(crate) accepted: u64,
    pub(crate) total_ms: f64,
    /// Windows the NaN guard ran again from their checkpoint and that then passed.
    pub(crate) healed: u64,
}

#[cfg(test)]
mod tests;

mod impl_adaptiveconfig;
#[allow(unused_imports)]
use impl_adaptiveconfig::p_bucket;
#[allow(unused_imports)]
use impl_adaptiveconfig::m_bucket;
#[allow(unused_imports)]
use impl_adaptiveconfig::logit;
#[allow(unused_imports)]
use impl_adaptiveconfig::sigmoid;
mod impl_adaptivepolicy;
mod impl_specstats;
