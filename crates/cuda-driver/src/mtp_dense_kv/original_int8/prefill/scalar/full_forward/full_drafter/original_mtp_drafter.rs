//! Root of OriginalMtpDrafter: declares its submodules (construction, round launch, chain finishing, pipelined chain,
//! chain gate, keep-bank) and holds their shared imports.

use super::{
    AcceptedWindow, AdmittedRound, CompletedOriginalMtpDraft, Context, DirectVerifierRows, DraftKvOutcome,
    DraftRoundRequest, DraftSampling, DraftTarget, Error, InFlightDraft, MTP_ORIGINAL_MAX_CELLS, MtpInt8Snapshot,
    MtpOriginalInt8, NativeHeadSelection, OriginalGpuEvent, OriginalGpuStream, OriginalGraphKey, OriginalGraphRegistry,
    OriginalMtpDraftProgram, OriginalMtpDrafter, OriginalMtpFullForward, OriginalMtpFullPolicy,
    OriginalMtpScalarPrefill, OriginalMtpStepOutput, OriginalVerifyWindow, PrefillRows, Rc, RecordRun, RepeatRowWindow,
    Result, RoundMode, SamplerParams, ScalarDraftKvSources, combine, validate_scalar_prefix,
};

mod original_mtp_drafter_chain_gate;
mod original_mtp_drafter_finish_chain;
mod original_mtp_drafter_pipelined_chain;
mod original_mtp_drafter_keep_bank;
mod original_mtp_drafter_launch_rounds;
mod original_mtp_drafter_new_draft;
