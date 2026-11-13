//! Groups the submodules `original_serve_engine_original_spec_engine`, `serve_engine_draft_commit`.
//! Split out of `original_serve_engine` to keep its files under the line limit.

use super::{
    CommittedWindow, DraftCompletion, DraftLimits, DraftPick, DraftStage, Error, FirstStage, MAX_T,
    OriginalDraftEngine, OriginalServeEngine, OriginalServePort, OriginalSpecEngine, Rc, Result, ServedWindow,
    TargetSeedRow,
};

mod original_serve_engine_original_spec_engine;
mod serve_engine_draft_commit;
