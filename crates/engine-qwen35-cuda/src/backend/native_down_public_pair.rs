//! One-load private PUBLIC generation pair; actual owner timings, never HTTP timings.
#[cfg(test)]
use super::prepare_prompt;
use super::{
    AtomicBool, CacheCounts, Digest, Driver, Duration, EvaluationExecution, EvaluationMeasurement, FRAME_LIMIT,
    FinishReason, Generation, GenerationEvent, GenerationFailure, GenerationRequest, GenerationSink, GenerationStream,
    GenerationTerminal, InheritedKarArchive, KAR_MTP_PROFILE, MODEL_DIGEST, ModelBinding, MtpContinuation, Mutex,
    Ordering, PathBuf, QUEUE, Qwen4ExpArtifact, Rc, SHARD0, SHARD1, Sha256, Shared, SystemClock, Tokenizer, Usage,
    VerifiedGgufFile, WindowWitness, emit_terminal, generate_mtp_resume, measurement, request, thread,
};
#[cfg(feature = "preview-path")]
use super::{DenseWeightCache, KarPleCache, MoeWeightCache, OutputStage, QwenSession};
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
