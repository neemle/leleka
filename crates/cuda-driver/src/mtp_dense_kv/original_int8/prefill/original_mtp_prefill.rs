//! Root of the MTP prefill recorder: declares the submodules that record block, kernel and projection commands,
//! walk the operands, run and settle the command list, and close the prefill.

use super::{
    A, Args, BufferHandle, Cmd, CompletedDraftKv, Context, DeviceBuffer, DraftKvFallback, DraftKvOutcome,
    DraftKvPolicy, DraftKvSources, DraftShape, ENTRIES, EmbeddingKind, Error, FLAG_WORDS, HOST_OFFSETS, HOST_RUNS,
    MTP_ORIGINAL_MAX_CELLS, Mod, MtpInt8Snapshot, MtpOriginalInt8, NativeBatchWorkspace, OriginalDeviceResidual,
    OriginalMtpEmbedding, OriginalMtpPrefill, OriginalMtpPrefillWeights, OriginalPromptRows, OriginalPromptSpan,
    PAGE_BYTES, Page, Pages, PrefillGeometry, PrefillRows, RESERVE_BYTES, Rc, RecordRun, Region, Result, Snapshot,
    WIDTHS, combine, fastdiv, q8_bytes, symbols, weight_extents, zero_bytes,
};

mod block_commands;
mod command_list_execution;
mod kernel_commands;
mod original_mtp_prefill_close;
mod projection_commands;
mod record_operands;
mod record_walk;
use record_operands::{
    Admit, AppendBlock, Block, Call, GrBufs, KernelAt, KernelShape, PageRuns, ProjectionAddresses, ProjectionDims,
    Stage, Staged,
};
