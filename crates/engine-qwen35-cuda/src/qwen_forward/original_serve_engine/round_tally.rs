//! Defines `RoundTally`.
//! Split out of `original_serve_engine` to keep its files under the line limit.

use super::{
    ADAPTIVE_DEFAULT, AdaptiveConfig, CommittedWindow, DraftCompletion, DraftLimits, DraftPick, DraftStage, EnvSource,
    Error, FirstDraftSeed, FirstStage, MAX_T, NanGuard, OriginalFirstDraftEngine, OriginalServeEngine,
    OriginalServePort, OriginalServeSettings, OriginalSpecController, OriginalSpecEngine, Result, ServeOutcome,
    ServeStop, SpecConfig, SpecError, SpecWindow, TracePort,
};

/// The produced-token and round counters of one served request, and why it stopped if a round decided that.
struct RoundTally {
    produced: usize,
    rounds: usize,
    stop: Option<ServeStop>,
}

mod original_serve_engine_original_first_draft;
mod original_serve_settings;
#[allow(unused_imports)]
pub(crate) use original_serve_settings::{ServeCallbacks, SpeculativeRequest, serve_request};
mod serve_rounds;
#[allow(unused_imports)]
use serve_rounds::serve_round;
#[allow(unused_imports)]
use serve_rounds::serve_rounds;
#[allow(unused_imports)]
pub(super) use serve_rounds::tr_port;
