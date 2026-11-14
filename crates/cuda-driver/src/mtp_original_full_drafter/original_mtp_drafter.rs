//! Groups the submodules `original_mtp_drafter_chain_gate`, `original_mtp_drafter_finish_chain`, `original_mtp_draft...
//! Split out of `full_drafter` to keep its files under the line limit.

use super::{
    AcceptedWindow, AdmittedRound, CompletedOriginalMtpDraft, Context, DirectVerifierRows, DraftKvOutcome,
    DraftRoundRequest, DraftSampling, DraftTarget, Error, InFlightDraft, MTP_ORIGINAL_MAX_CELLS, MtpInt8Snapshot,
    MtpOriginalInt8, NativeHeadSelection, OriginalGpuEvent, OriginalGpuStream, OriginalGraphKey, OriginalGraphRegistry,
    OriginalMtpDraftProgram, OriginalMtpDrafter, OriginalMtpFullForward, OriginalMtpFullPolicy,
    OriginalMtpScalarPrefill, OriginalMtpStepOutput, OriginalVerifyWindow, PrefillRows, Rc, RecordRun, RepeatRowWindow,
    Result, RoundMode, SamplerParams, ScalarDraftKvSources, combine, validate_scalar_prefix,
};

#[path = "original_mtp_drafter/original_mtp_drafter_chain_gate.rs"]
mod original_mtp_drafter_chain_gate;
#[path = "original_mtp_drafter/original_mtp_drafter_finish_chain.rs"]
mod original_mtp_drafter_finish_chain;
#[path = "original_mtp_drafter/original_mtp_drafter_pipelined_chain.rs"]
mod original_mtp_drafter_pipelined_chain;
#[path = "original_mtp_drafter/original_mtp_drafter_keep_bank.rs"]
mod original_mtp_drafter_keep_bank;
#[path = "original_mtp_drafter/original_mtp_drafter_launch_rounds.rs"]
mod original_mtp_drafter_launch_rounds;
#[path = "original_mtp_drafter/original_mtp_drafter_new_draft.rs"]
mod original_mtp_drafter_new_draft;
