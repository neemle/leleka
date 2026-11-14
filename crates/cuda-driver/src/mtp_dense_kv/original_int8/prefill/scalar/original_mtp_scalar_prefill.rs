//! Groups the submodules `call_admission`, `group_capture`, `group_loop` and 5 more.
//! Split out of `scalar` to keep its files under the line limit.

use super::{
    Arg, Arguments, BufferHandle, Context, DeviceBuffer, DraftKvOutcome, ENTRIES, EmbeddingKind, Error, GR_ENTRIES,
    KV_ENTRIES, LaunchShape, MAX_PROMPT, MTP_ORIGINAL_MAX_CELLS, MTP_ORIGINAL_PINNED_HOST_BYTES, Module,
    MtpInt8Snapshot, MtpOriginalInt8, NativeBatchWorkspace, OriginalDeviceResidual, OriginalGpuStream,
    OriginalGraphKey, OriginalGraphRegistry, OriginalLayoutSetup, OriginalMtpEmbedding, OriginalMtpGrVariant,
    OriginalMtpPrefill, OriginalMtpRetainedScalarWeights, OriginalMtpScalarPolicy, OriginalMtpScalarPrefill,
    OriginalMtpScalarWeights, OriginalPromptRows, OriginalPromptSpan, OriginalStreamKind, Page, PrefillRows,
    ProjectionBuffers, RESERVE_BYTES, Rc, RecordRun, RefCell, Result, SCALAR_FLAGS, ScalarCommand,
    ScalarDraftKvSources, Scratch, TAIL_ENTRIES, checked, combine, mapped_records, zero_bytes,
};

mod call_admission;
mod group_capture;
mod group_loop;
mod kernel_commands;
mod original_mtp_scalar_prefill_admit_new;
mod original_mtp_scalar_prefill_close;
mod original_mtp_scalar_prefill_record_gr;
mod record_operands;
use record_operands::{
    Cap, ExternalOwners, GrRows, GroupSpan, PagePublication, ScalarCall, ScalarGroupSources, ScalarOperands,
    ScalarStaged,
};
