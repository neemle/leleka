//! RoundTally, the produced-token and round counters of one served request and why it stopped, with the submodules
//! that run the request: settings, the round loop and the first-draft stage.

use super::{
    ADAPTIVE_DEFAULT, AdaptiveConfig, CommittedWindow, DraftCompletion, DraftLimits, DraftPick, DraftStage, EnvSource,
    Error, FirstDraftSeed, FirstStage, MAX_T, NanGuard, OriginalFirstDraftEngine, OriginalServeEngine,
    OriginalServePort, OriginalServeSettings, OriginalSpecController, OriginalSpecEngine, Result, ServeOutcome,
    ServeStop, SpecConfig, SpecContext, SpecError, SpecWindow, TracePort,
};

/// The produced-token and round counters of one served request, and why it stopped if a round decided that.
struct RoundTally {
    produced: usize,
    rounds: usize,
    stop: Option<ServeStop>,
}

mod first_draft_engine_for_serve_engine;
mod original_serve_settings;
pub(crate) use original_serve_settings::{ServeCallbacks, SpeculativeRequest, serve_request};
mod serve_rounds;
use serve_rounds::serve_rounds;
