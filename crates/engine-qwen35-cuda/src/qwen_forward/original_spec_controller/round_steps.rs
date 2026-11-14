//! The methods of `OriginalSpecController` by step of a round: start a request, verify a window, commit it.
//! Separate from `original_spec_controller`, which holds the type and the end of the round.

use super::{
    AdaptivePolicy, Choice, CommittedRound, DraftBatch, DraftPolicy, Error, MAX_T, NanGuard, Offer, Origin,
    OriginalSpecController, OriginalSpecEngine, PrefixMemo, Rc, Request, Result, SpecConfig, SpecError, SpecResult,
    SpecStats, SuffixDrafter, WindowFailure,
};

mod commit_round_steps;
mod verify_round_steps;
use verify_round_steps::{Round, window_inputs};
mod original_spec_controller_start_request;
mod original_spec_controller_verify_commit;
