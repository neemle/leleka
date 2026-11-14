//! One-load private PUBLIC generation pair; actual owner timings, never HTTP timings.
use super::{
    Arc, AtomicBool, AtomicU64, BACKEND_API_VERSION, Backend, BackendCapabilities, BackendError, BackendIdentity,
    CacheCounts, Clock, ContractError, DeferredTail, Digest, Driver, Duration, ErrorCode, EvaluationExecution,
    EvaluationMeasurement, EvaluationObserver, ExperimentalConfig, ExpertSource, FRAME_LIMIT, FinishReason, Generation,
    GenerationEvent, GenerationFailure, GenerationRequest, GenerationSink, GenerationStream, GenerationTerminal,
    InferenceMode, InheritedKarArchive, InputBindingError, KAR_MTP_PROFILE, KarArchiveRef, KarExpertLevels,
    KarExpertSource, KarExpertSourceConfig, LOAD_CONFIG_VERSION, LoadedModel, MODEL_DIGEST, MeasurementFailure,
    ModelBinding, ModelDescriptor, MtpContinuation, Mutex, Ordering, OriginalServeChoice, OriginalServeMode,
    OriginalServeOptions, PathBuf, PrefixCacheOptions, PrefixTail, QUEUE, Qwen4ExpArtifact, Qwen35Cuda,
    Qwen35CudaStart, Rc, Receiver, RecentIds, RuntimeConfig, SHARD0, SHARD1, Sha256, Shared, SupportedModelTuple,
    SyncSender, SystemClock, Tokenizer, Usage, VerifiedGgufFile, WindowWitness, emit_terminal, error,
    generate_mtp_resume, load, measurement, owner, request, spawn, thread,
};
#[cfg(feature = "preview-path")]
use super::{
    DenseWeightCache, Dimension, InputConstants, Instant, KarPleCache, MoeWeightCache, MtpDecoder, MtpWindowError,
    MtpWindowSpec, OutputStage, Position, QwenForward, QwenSession, ResidentConversations, ResidentPolicy,
    TargetStepProduct, TokenId, session,
};
#[cfg(test)]
use super::prepare_prompt;
use serde_json::{Value, json};
use std::{
    env,
    fs::OpenOptions,
    io::{Read, Write},
    os::unix::fs::OpenOptionsExt,
    panic::{AssertUnwindSafe, catch_unwind, resume_unwind},
};
// EXACT existing daemon pure renderer, Effort::None. No hand-built ChatML.
mod long_public_preflight;
use leleka_gateway_text::prompt as public_renderer;
// Files, request framing and counters shared with the candidate-only proofs (native_down_candidate_only.rs).
#[path = "native_down_pair_io.rs"]
mod pair_io;
use pair_io::*;
// One actual owner generation, and the run of the pair on the one loaded owner.
mod pair_arm;
use pair_arm::*;
mod pair_run;

#[test]
#[ignore = "ROOT one-load public paired owner generation; no serving overlap"]
fn pinned_single_load_public_native_vs_native_down_outer256_pair() {
    pair_run::run();
}
