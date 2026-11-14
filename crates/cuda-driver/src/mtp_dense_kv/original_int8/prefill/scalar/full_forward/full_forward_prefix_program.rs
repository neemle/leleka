//! Root of the full-forward program builder: separates the alias-checking program assembly from the prefix command
//! recording, and holds their shared imports.

use super::{
    Arg, Arguments, BufferHandle, Context, DeviceBuffer, DraftKvPolicy, EmbeddingKind, Error, F, FA, ForwardPrefix,
    FullCommand, LaunchShape, MTP_ORIGINAL_MAX_CELLS, MTP_ORIGINAL_WINDOW, Module, MtpOriginalInt8,
    OriginalMtpEmbedding, OriginalMtpForwardProgram, OriginalMtpFullForward, OriginalMtpFullPolicy,
    OriginalMtpNativeGather, OriginalMtpRetainedPrefix, OriginalMtpScalarPolicy, OriginalMtpScalarPrefill,
    PrefixEmbedding, PrefixOwners, PrefixRows, ProjectionBuffers, Rc, Result, ScalarAddrs, ScalarCommand,
    ScalarPrefixPlan, TAIL_FLAGS, TailArgs, abi, checked, full_abi, validate_scalar_prefix,
};

mod full_forward_program_alias_checks;
mod original_mtp_full_forward;
