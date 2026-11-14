//! Groups the submodules `draft_rounds`, `original_mtp_actor_adopt_loaded`.
//! Split out of `loaded` to keep its files under the line limit.

use super::{
    AcceptedWindow, ActorRefusal, CompletedOriginalMtpDraft, Context, CoupledDraftHost, CoupledPlan, CoupledPreference,
    CoupledSetupReceipt, DraftOutput, DraftSampling, DraftSettings, DraftTarget, Error, KvPlan, LoadedOwners,
    MtpInt8Snapshot, MtpOriginalInt8, OriginalMtpActor, OriginalMtpDrafter, OriginalMtpFullPolicy,
    OriginalMtpLoadEvidence, OriginalMtpLoadFailure, OriginalMtpLoadPlan, OriginalMtpLoadedParts,
    OriginalMtpRetainedFullWeights, RepeatRowWindow, Result, SamplerParams, SetupDisposition, inconsistent, mismatch,
    setup_disposition,
};

#[path = "original_mtp_actor/draft_rounds.rs"]
mod draft_rounds;
#[path = "original_mtp_actor/original_mtp_actor_adopt_loaded.rs"]
mod original_mtp_actor_adopt_loaded;
