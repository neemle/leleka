//! Settings of the decode path: the speculative-decode loop, its A/B controls and its bring-up traces.
use super::parse::{equals, number, on_unless_off, set_and_not_zero, text_is_one_of};
use super::source::EnvSource;
use std::ffi::OsString;

/// The spellings that restore the earlier draft order (`LELEKA_SERVE_DRAFT_AFTER_COMMIT`).
pub(crate) const DRAFT_AFTER_COMMIT_ON: [&str; 2] = ["on", "1"];

/// What the host does with the next window's PLE rows while the GPU drafts (`LELEKA_PLE_ON_CHAIN`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum PleOnChain {
    /// Every row is gathered when the window is built, after the draft (the earlier order).
    Off,
    /// Each row is gathered as soon as its token is known, behind the draft step that is running.
    On,
    /// As `On`, and every row the window takes is also gathered directly and compared bit for bit (identity check).
    Verify,
}

/// What the operator chose for the speculative decode loop.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct DecodeSettings {
    /// `STRATA_SPEC_COUPLED`: set, non-empty and not `0`.
    pub(crate) coupled: bool,
    /// `LELEKA_SERVE_OVERLAP`: on unless `off` or `0` (the draft is enqueued while the commit runs).
    pub(crate) overlap: bool,
    /// `LELEKA_SERVE_DRAFT_AFTER_COMMIT` is `on` or `1`: the draft stream waits for the commit event.
    pub(crate) draft_after_commit: bool,
    /// `LELEKA_SERVE_PUBLISH=serial`: the per-layer checkpoint publication (A/B control of the batched one).
    pub(crate) publish_serial: bool,
    /// `LELEKA_SERVE_ADAPT_DEFER`: on unless `off` or `0`.
    pub(crate) adapt_defer: bool,
    /// `LELEKA_SUFFIX_RESET`: the suffix table is reset sparsely unless the value is exactly `full`.
    pub(crate) suffix_reset_sparse: bool,
    /// `LELEKA_SPEC_TRACE`: set, non-empty and not `0`.
    pub(crate) spec_trace: bool,
    /// `LELEKA_SPEC_STATS`: set, non-empty and not `0`.
    pub(crate) spec_stats: bool,
    /// `LELEKA_TRACE_LOGPROBS`: the top-k of the logprob trace, a `usize` above zero (not trimmed).
    pub(crate) trace_logprobs: Option<usize>,
    /// `LELEKA_TRACE_DRAFT=1`: one line per completed draft.
    pub(crate) trace_draft: bool,
    /// `LELEKA_TRACE_RESIDUAL`: the directory the residual trace is written to, as set.
    pub(crate) trace_residual: Option<OsString>,
    /// `LELEKA_PLE_ON_CHAIN`: `on`/`1` or `verify`; anything else (also unset) is off.
    pub(crate) ple_on_chain: PleOnChain,
}

impl DecodeSettings {
    pub(super) fn from_source(env: &impl EnvSource) -> Self {
        Self {
            coupled: set_and_not_zero(env, "STRATA_SPEC_COUPLED"),
            overlap: on_unless_off(env, "LELEKA_SERVE_OVERLAP"),
            draft_after_commit: text_is_one_of(
                env.get("LELEKA_SERVE_DRAFT_AFTER_COMMIT").as_deref(),
                &DRAFT_AFTER_COMMIT_ON,
            ),
            publish_serial: equals(env, "LELEKA_SERVE_PUBLISH", "serial"),
            adapt_defer: on_unless_off(env, "LELEKA_SERVE_ADAPT_DEFER"),
            suffix_reset_sparse: !equals(env, "LELEKA_SUFFIX_RESET", "full"),
            spec_trace: set_and_not_zero(env, "LELEKA_SPEC_TRACE"),
            spec_stats: set_and_not_zero(env, "LELEKA_SPEC_STATS"),
            trace_logprobs: number::<usize>(env, "LELEKA_TRACE_LOGPROBS").filter(|k| *k > 0),
            trace_draft: equals(env, "LELEKA_TRACE_DRAFT", "1"),
            trace_residual: env.get_os("LELEKA_TRACE_RESIDUAL"),
            ple_on_chain: ple_on_chain(env.get("LELEKA_PLE_ON_CHAIN").as_deref()),
        }
    }
}

fn ple_on_chain(value: Option<&str>) -> PleOnChain {
    match value {
        Some("on" | "1") => PleOnChain::On,
        Some("verify") => PleOnChain::Verify,
        _ => PleOnChain::Off,
    }
}
