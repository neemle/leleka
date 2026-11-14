//! Groups the submodules `full_forward_program_alias_checks`, `original_mtp_full_forward`.
//! Split out of `full_forward` to keep its files under the line limit.

use super::{
    Arg, Arguments, BufferHandle, Context, DeviceBuffer, DraftKvPolicy, EmbeddingKind, Error, F, FA, ForwardPrefix,
    FullCommand, LaunchShape, MTP_ORIGINAL_MAX_CELLS, MTP_ORIGINAL_WINDOW, Module, MtpOriginalInt8,
    OriginalMtpEmbedding, OriginalMtpForwardProgram, OriginalMtpFullForward, OriginalMtpFullPolicy,
    OriginalMtpNativeGather, OriginalMtpRetainedPrefix, OriginalMtpScalarPolicy, OriginalMtpScalarPrefill,
    PrefixEmbedding, PrefixOwners, PrefixRows, ProjectionBuffers, Rc, Result, ScalarAddrs, ScalarCommand,
    ScalarPrefixPlan, TAIL_FLAGS, TailArgs, abi, checked, full_abi, validate_scalar_prefix,
};

#[path = "full_forward_prefix_program/full_forward_program_alias_checks.rs"]
mod full_forward_program_alias_checks;
#[path = "full_forward_prefix_program/original_mtp_full_forward.rs"]
mod original_mtp_full_forward;
