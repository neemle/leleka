//! Offline replay of captured agent traffic (`LELEKA_CAPTURE_DIR` of `leleka-inference`): every recorded prompt is
//! served in order on one stack, greedy, with the recorded output length as the budget, so decode tuning (window width,
//! draft floor, expert tier, caches) is measured on the real shape of an agent session without a client. It reports per
//! request the re-prefilled tokens, TTFT, decode tokens / ms, rounds, tokens per round and how far the greedy output
//! agrees with the recording, and for the whole run the weighted decode tok/s (total tokens / total decode time) and
//! tokens per round.
//!
//! * `LELEKA_ORIGINAL_SERVE_REPLAY=yes`   explicit opt-in, plus the model inputs of `backend_original_serve_smoke.rs`;
//! * `LELEKA_REPLAY_DIR`                  capture directory (`req-NNNNNN.json`, replayed in file-name order);
//! * optional `LELEKA_REPLAY_FIRST` / `LELEKA_REPLAY_COUNT`  window of requests (default all);
//! * optional `LELEKA_REPLAY_PREFIX_TAIL` (`off` | `prompt` | `reply`: checkpoints at the end of a request) and
//!   `LELEKA_REPLAY_OUT` (a file that receives one `REPLAY-OUT #n ids` line per request, to compare arms token for
//!   token);
//! * optional `LELEKA_REPLAY_MAX_NEW`    cap on the decode budget of every request (a time-to-first-token study does
//!   not need the whole recorded reply; with a cap the next prompt no longer extends this one's reply, which is fine
//!   for a grid-only cache);
//! * optional `LELEKA_REPLAY_SPEC_MIN_P` (0 = the shipped default), `LELEKA_REPLAY_CAPACITY` (2048),
//!   `LELEKA_REPLAY_MAX_CONTEXT` (262144), `LELEKA_REPLAY_PREFIX_MIB` (`auto` | MiB: the prefix cache instead of the
//!   conversation cache), `LELEKA_ORIGINAL_SERVE_BUDGET_GIB` (24) and the VRAM expert tier environment of the smoke.
//!
//! * `LELEKA_REPLAY_REPS` (default 1) passes over the selected requests; with `LELEKA_SPEC_ARMS` (window policies, see
//!   `OriginalServeSettings::arms_from_environment`) a warm-up pass runs first (arm 0, labelled `warm`, to be
//!   discarded) and then `REPS x arms` passes, pass q of repetition r served by arm (q + r) mod arms, so every arm
//!   meets every cache state; each pass prints `REPLAY PASS`;
//! * `LELEKA_REPLAY_FORCE=1`  teacher forcing (`quality_force`): every arm decodes exactly the recorded text, so arms
//!   do identical work and differ only in how they speculate (acceptance is measured against the recording).
//!
//! A recorded request with non-greedy sampling is replayed greedily (said in the output). Captures are private data
//! (the user's conversation) and stay out of Git.
//!
//! Run (inside a holder job): `<test binary> --ignored --nocapture original_serve_replay_smoke`.
use super::super::qwen_forward::original_serve_stack::dbg_el;
use super::{
    Arc, AtomicBool, AtomicU64, BACKEND_API_VERSION, Backend, BackendCapabilities, BackendError, BackendIdentity,
    CacheCounts, Clock, ContractError, DeferredTail, Digest, Driver, Duration, ErrorCode, EvaluationMeasurement,
    EvaluationObserver, ExperimentalConfig, ExpertSource, FinishReason, GenerationEvent, GenerationRequest,
    GenerationSink, GenerationStream, GenerationTerminal, InferenceMode, InheritedKarArchive, InputBindingError,
    KarArchiveRef, KarExpertLevels, KarExpertSource, KarExpertSourceConfig, LOAD_CONFIG_VERSION, LoadedModel,
    MeasurementFailure, ModelBinding, ModelDescriptor, Mutex, Ordering, OriginalServeChoice, OriginalServeMode,
    OriginalServeOptions, PathBuf, PrefixCacheOptions, PrefixTail, Qwen4ExpArtifact, Qwen35Cuda, Qwen35CudaStart, Rc,
    Receiver, RecentIds, Reply, RuntimeConfig, SHARD0, SHARD1, Sha256, SupportedModelTuple, SyncSender, SystemClock,
    Tokenizer, Usage, VerifiedGgufFile, WindowWitness, config, request,
};
#[cfg(feature = "preview-path")]
use super::{
    DenseWeightCache, Dimension, InputConstants, Instant, KarPleCache, MoeWeightCache, MtpDecoder, MtpWindowError,
    MtpWindowSpec, OutputStage, Position, QwenForward, QwenSession, ResidentConversations, ResidentPolicy,
    TargetStepProduct, TokenId,
};
use crate::qwen_forward::{
    original_serve_request::{ServeError, ServeRequest},
    original_serve_stack::{OriginalServeStack, PrefixBudget, PrefixConfig, StackConfig},
};
use std::env;

#[path = "backend_original_serve_replay/arm_flags.rs"]
mod arm_flags;
#[path = "backend_original_serve_replay/load.rs"]
mod load;
#[path = "backend_original_serve_replay/pass.rs"]
mod pass;
#[path = "backend_original_serve_replay/run.rs"]
mod run;

#[test]
#[ignore = "one explicitly scheduled inherited KAR+MTP load and GPU; replay of captured agent traffic"]
fn original_serve_replay_smoke() {
    run::run();
}

#[path = "backend_original_serve_replay/required_path.rs"]
mod required_path;
#[allow(unused_imports)]
use required_path::required_path;
