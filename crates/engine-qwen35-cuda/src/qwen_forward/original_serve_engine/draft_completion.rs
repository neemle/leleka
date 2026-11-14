//! The draft half of OriginalServeEngine: the commit-before-draft protocol (`serve_engine_draft_commit`) and the
//! OriginalSpecEngine face the speculative controller drives (`spec_engine_for_serve_engine`).

use super::{
    CommittedWindow, DraftCompletion, DraftLimits, DraftPick, DraftStage, Error, FirstStage, MAX_T,
    OriginalDraftEngine, OriginalServeEngine, OriginalServePort, OriginalSpecEngine, Rc, Result, ServedWindow,
    TargetSeedRow,
};

mod spec_engine_for_serve_engine;
mod serve_engine_draft_commit;
