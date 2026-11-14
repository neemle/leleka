//! Groups the submodules `prompt_chunk_forward`, `prompt_executor_close`.
//! Split out of `original_prompt_executor` to keep its files under the line limit.

use super::{
    BoundLayerKind, Carrier, ChunkCaches, ChunkDraft, ChunkInFlight, ChunkRollback, ChunkWork, Context,
    DenseWeightCache, Error, InputStage, KarPleCache, ModelBinding, MoeWeightCache, OpenChunk, OriginalDraftKvPending,
    OriginalMtpPrefill, OriginalMtpRetainedScalarWeights, OriginalMtpScalarPolicy, OriginalPrefillArena,
    OriginalPromptDevice, OriginalPromptDraftOutcome, OriginalPromptEmbedding, OriginalPromptExecutor,
    OriginalPromptPending, OriginalPromptSample, OriginalPromptTxn, PStage, PromptChunkSource, PromptChunkTarget,
    PromptDeviceFinal, PromptDeviceNormedRows, PromptDeviceRows, PromptDeviceSource, PromptInputStage, PromptWeights,
    QsaLayerDevices, QwenSession, Result, RetainedOriginalMtpWeights, RowsUpload, Stage, StagedInput, TokenId,
    driver_error, prof, staged_input_enabled,
};

#[path = "prompt_executor_forward_and_close/prompt_chunk_forward.rs"]
mod prompt_chunk_forward;
#[path = "prompt_executor_forward_and_close/prompt_executor_close.rs"]
mod prompt_executor_close;
