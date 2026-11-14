//! Parent module of the MTP draft actor: one child for adopting loaded owners and one for draft rounds,
//! both adding methods to OriginalMtpActor; shares their imports.

use super::{
    AcceptedWindow, ActorRefusal, CompletedOriginalMtpDraft, Context, CoupledDraftHost, CoupledPlan, CoupledPreference,
    CoupledSetupReceipt, DraftOutput, DraftSampling, DraftSettings, DraftTarget, Error, KvPlan, LoadedOwners,
    MtpInt8Snapshot, MtpOriginalInt8, OriginalMtpActor, OriginalMtpDrafter, OriginalMtpFullPolicy,
    OriginalMtpLoadEvidence, OriginalMtpLoadFailure, OriginalMtpLoadPlan, OriginalMtpLoadedParts,
    OriginalMtpRetainedFullWeights, RepeatRowWindow, Result, SamplerParams, SetupDisposition, inconsistent, mismatch,
    setup_disposition,
};

mod draft_rounds;
mod original_mtp_actor_adopt_loaded;
