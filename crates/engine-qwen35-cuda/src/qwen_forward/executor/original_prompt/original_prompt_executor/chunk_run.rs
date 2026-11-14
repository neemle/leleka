//! Running and closing a prompt chunk on the executor: the forward pass over the arena and the consuming `close`.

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

mod prompt_chunk_forward;
mod prompt_executor_close;
