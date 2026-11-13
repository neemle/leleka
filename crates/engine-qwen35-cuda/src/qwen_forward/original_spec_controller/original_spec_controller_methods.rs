//! Groups the submodules `commit_parts`, `verify_parts`, `original_spec_controller_start_request` and 1 more.
//! Split out of `original_spec_controller` to keep its files under the line limit.

use super::{
    AdaptivePolicy, Choice, CommittedRound, DraftBatch, DraftPolicy, Error, MAX_T, NanGuard, Offer, Origin,
    OriginalSpecController, OriginalSpecEngine, PrefixMemo, Rc, Request, Result, SpecConfig, SpecError, SpecResult,
    SpecStats, SuffixDrafter, WindowFailure,
};

mod commit_parts;
mod verify_parts;
use verify_parts::{Round, window_inputs};
mod original_spec_controller_start_request;
mod original_spec_controller_verify_commit;
