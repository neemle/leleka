//! RoundTally, the produced-token and round counters of one served request and why it stopped, with the submodules
//! that run the request: settings, the round loop and the first-draft stage.

#[cfg(test)]
use super::FirstDraftSeed;
use super::{
    ADAPTIVE_DEFAULT, AdaptiveConfig, CommittedWindow, DraftCompletion, DraftLimits, EnvSource, MAX_T, NanGuard,
    OriginalServePort, OriginalServeSettings, OriginalSpecController, OriginalSpecEngine, Result, ServeOutcome,
    ServeStop, SpecConfig, SpecContext, SpecError, SpecWindow, TracePort,
};
#[cfg(test)]
use super::{DraftPick, DraftStage, Error, FirstStage, OriginalFirstDraftEngine, OriginalServeEngine};

/// The produced-token and round counters of one served request, and why it stopped if a round decided that.
struct RoundTally {
    produced: usize,
    rounds: usize,
    stop: Option<ServeStop>,
}

#[cfg(test)]
mod first_draft_engine_for_serve_engine;
mod original_serve_settings;
pub(crate) use original_serve_settings::{ServeCallbacks, SpeculativeRequest, serve_request};
mod serve_rounds;
use serve_rounds::serve_rounds;
