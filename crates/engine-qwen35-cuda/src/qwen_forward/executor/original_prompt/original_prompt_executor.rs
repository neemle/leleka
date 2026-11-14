//! Impl family of `OriginalPromptExecutor`, the owner of every device resource of the layer-major Original prefill
//! (prompt rows, GDN, QSA, MTP). The children share this import list: construction and parking, chunk forward,
//! retirement.

use super::{
    BoundLayerKind, Carrier, ChunkCaches, ChunkDraft, ChunkInFlight, ChunkRollback, ChunkWork, Context,
    DenseWeightCache, Dimension, DraftAttachmentTables, DraftAttachmentTarget, Error, ExecutorSizing, ExecutorTarget,
    GrNativeProfile, InputStage, KarPleCache, LayerId, ModelBinding, MoeWeightCache, OpenChunk, OriginalDraftKvPending,
    OriginalDraftSession, OriginalMtpFullAssembly, OriginalMtpFullOwner, OriginalMtpLoadError, OriginalMtpPrefill,
    OriginalMtpRetainedScalarWeights, OriginalMtpScalarPolicy, OriginalPrefillArena, OriginalPromptDevice,
    OriginalPromptDraftOutcome, OriginalPromptEmbedding, OriginalPromptExecutor, OriginalPromptPending,
    OriginalPromptSample, OriginalPromptTxn, OriginalSessionCheckpoint, PStage, ParkedBlock, ParkedSession,
    PleBf16Mode, PromptChunkSource, PromptChunkTarget, PromptDeviceFinal, PromptDeviceNormedRows, PromptDeviceRows,
    PromptDeviceSource, PromptInputStage, PromptWeights, QsaLayerDevices, QsaNativePacking, QwenSession,
    ResidentQsaLayer, ResidentQsaOwners, ResidentQsaPrior, Result, RetainedOriginalMtpWeights, RowsUpload, RtMtpLoad,
    SpanExport, Stage, StagedInput, TokenId, driver_error, prof, staged_input_enabled,
};

mod construction_and_parking;
mod prompt_executor_forward_and_close;
mod prompt_executor_retire_owners;
