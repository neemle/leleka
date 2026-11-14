//! Groups the submodules `block_commands`, `kernel_commands`, `original_mtp_prefill_close` and 4 more.
//! Split out of `prefill` to keep its files under the line limit.

use super::{
    A, Args, BufferHandle, Cmd, CompletedDraftKv, Context, DeviceBuffer, DraftKvFallback, DraftKvOutcome,
    DraftKvPolicy, DraftKvSources, ENTRIES, EmbeddingKind, Error, FLAG_WORDS, HOST_OFFSETS, HOST_RUNS,
    MTP_ORIGINAL_MAX_CELLS, Mod, MtpInt8Snapshot, MtpOriginalInt8, NativeBatchWorkspace, OriginalDeviceResidual,
    OriginalMtpEmbedding, OriginalMtpPrefill, OriginalMtpPrefillWeights, OriginalPromptRows, OriginalPromptSpan,
    PAGE_BYTES, Page, Pages, PrefillGeometry, PrefillRows, RESERVE_BYTES, Rc, RecordRun, Region, Result, Snapshot,
    WIDTHS, combine, fastdiv, q8_bytes, symbols, zero_bytes,
};

#[path = "original_mtp_prefill/block_commands.rs"]
mod block_commands;
#[path = "original_mtp_prefill/kernel_commands.rs"]
mod kernel_commands;
#[path = "original_mtp_prefill/original_mtp_prefill_close.rs"]
mod original_mtp_prefill_close;
#[path = "original_mtp_prefill/projection_commands.rs"]
mod projection_commands;
#[path = "original_mtp_prefill/record_operands.rs"]
mod record_operands;
#[path = "original_mtp_prefill/record_walk.rs"]
mod record_walk;
#[path = "original_mtp_prefill/run_and_settle.rs"]
mod run_and_settle;
#[allow(unused_imports)]
use record_operands::{
    Admit, AppendBlock, Block, Call, GrBufs, KernelAt, KernelShape, PageRuns, ProjectionAddresses, ProjectionDims,
    Stage, Staged, WEIGHT_EXTENTS,
};
