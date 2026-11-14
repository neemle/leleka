//! Construction of an `OriginalPromptExecutor` and the parking of its session state. Builds the device owners and the
//! twelve resident QSA layers; parks, imports and restores the session for the prefix cache.

use super::{
    BoundLayerKind, Context, DenseWeightCache, Dimension, DraftAttachmentTables, DraftAttachmentTarget, Error,
    ExecutorSizing, ExecutorTarget, GrNativeProfile, LayerId, ModelBinding, MoeWeightCache, OriginalDraftSession,
    OriginalMtpFullAssembly, OriginalMtpFullOwner, OriginalMtpLoadError, OriginalPromptEmbedding,
    OriginalPromptExecutor, OriginalSessionCheckpoint, ParkedBlock, ParkedSession, PleBf16Mode, PromptWeights,
    QsaNativePacking, QwenSession, ResidentQsaLayer, ResidentQsaOwners, ResidentQsaPrior, Result,
    RetainedOriginalMtpWeights, RtMtpLoad, SpanExport, driver_error,
};

mod executor_construction;
mod session_park_and_qsa_owners;
