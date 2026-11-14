//! Opt-in GPU smoke of the Original serve stack: prompt conditioning, verified-window decode with MTP
//! drafting and commit, reset between requests, cancellation and sampling. It proves the wiring ends to end
//! on a real device and a real model; it carries no numerical reference (greedy determinism across a reset
//! is the check that the reset really returns to the empty prompt).
//!
//! Needs the operator-owned inputs the other single-load proofs take:
//! * `LELEKA_ORIGINAL_SERVE_SMOKE=yes`            explicit opt-in (one GPU, one load);
//! * `LELEKA_STRA169_KAR_FD`, `LELEKA_STRA169_KAR_PROVENANCE`   the inherited sealed KAR archive;
//! * `LELEKA_STRA169_IQ3S_SHARD0`, `LELEKA_STRA169_IQ3S_SHARD1`  the pinned GGUF shards;
//! * `LELEKA_STRA169_MTP_PACK`, `LELEKA_STRA169_MTP_STAGING`     the pinned MTP pack and its staging dir;
//! * optional `LELEKA_ORIGINAL_SERVE_RT_DIR`      an Original `--mtp DIR` bank instead of the pinned pack;
//! * optional `LELEKA_ORIGINAL_SERVE_CAPACITY`    prompt chunk capacity (default 1024);
//! * optional `LELEKA_ORIGINAL_SERVE_BUDGET_GIB`  context budget (default 28);
//! * optional VRAM expert tier (`ExpertTierConfig::from_environment`): `LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS`
//!   (`auto` | N), `LELEKA_ORIGINAL_SERVE_EXPERT_PROFILE` (STRP profile), `LELEKA_ORIGINAL_SERVE_EXPERT_PER_LAYER`
//!   (`yes`), `LELEKA_ORIGINAL_SERVE_PCIE_FRAC`, `LELEKA_ORIGINAL_SERVE_ADAPT_EVERY` / `_ADAPT_SWAPS`,
//!   `LELEKA_ORIGINAL_SERVE_VRAM_RESERVE_MIB` / `_DECODE_RESERVE_MIB`, `LELEKA_ORIGINAL_SERVE_PREFILL_BORROW` (`no`).
//!   With the tier on, greedy outputs may differ from a tier-off run (GPU experts round differently); the
//!   reset determinism checks still hold within one configuration.
//!
//! Every request prints `DBG timing ...`: prompt ms, decode ms, produced tokens and decode tok/s (wall clock,
//! including the per-request verifier assembly), plus the tier's hit/miss counters when it is on.
//!
//! Run: `cargo test -p leleka-engine-qwen35-cuda --features cuda-driver -- --ignored original_serve_smoke`.
//! While the verifier window producers listed in `UNBOUND_PRODUCERS` are unbound the stack refuses to open
//! with the first missing producer's name; that refusal is the expected result of this smoke until they land.
use super::super::qwen_forward::original_serve_stack::dbg_el;
use super::{
    Arc, AtomicBool, AtomicU64, BACKEND_API_VERSION, Backend, BackendCapabilities, BackendError, BackendIdentity,
    CacheCounts, Clock, ContractError, DeferredTail, Digest, Driver, Duration, ErrorCode, EvaluationMeasurement,
    EvaluationObserver, ExperimentalConfig, ExpertSource, FinishReason, GenerationEvent, GenerationRequest,
    GenerationSink, GenerationStream, GenerationTerminal, InferenceMode, InheritedKarArchive, InputBindingError,
    KarArchiveRef, KarExpertLevels, KarExpertSource, KarExpertSourceConfig, LOAD_CONFIG_VERSION, LoadedModel,
    MeasurementFailure, ModelBinding, ModelDescriptor, Mutex, Ordering, OriginalServeChoice, OriginalServeMode,
    OriginalServeOptions, PathBuf, PrefixCacheOptions, PrefixTail, Qwen4ExpArtifact, Qwen35Cuda, Qwen35CudaStart, Rc,
    Receiver, RecentIds, RuntimeConfig, SHARD0, SHARD1, Sha256, SupportedModelTuple, SyncSender, SystemClock,
    Tokenizer, Usage, VerifiedGgufFile, WindowWitness, config, load, original_prompt, probes,
};
#[cfg(all(test, target_arch = "x86_64"))]
use super::original_serve_arms;
#[cfg(feature = "preview-path")]
use super::{
    DenseWeightCache, Dimension, InputConstants, Instant, KarPleCache, MoeWeightCache, MtpDecoder, MtpWindowError,
    MtpWindowSpec, OutputStage, Position, QwenForward, QwenSession, ResidentConversations, ResidentPolicy,
    TargetStepProduct, TokenId,
};
use crate::qwen_forward::{
    original_serve_request::{RequestSampling, ServeError, ServeRequest},
    original_serve_stack::{OriginalServeStack, StackConfig},
};
use std::env;

const PROMPT: &str = "The capital of France is Paris. The capital of Germany is Berlin. The capital of Italy is";

fn required_path(name: &str) -> PathBuf {
    env::var_os(name).map(PathBuf::from).unwrap_or_else(|| panic!("missing operator-owned smoke input {name}"))
}

fn request(
    prompt: &[u32],
    max_new: usize,
    sampler: Option<&leleka_sampler_ref::SamplerParams>,
    eos: u32,
) -> ServeRequest {
    ServeRequest::new(
        prompt.iter().map(|&t| t as i32).collect(),
        max_new,
        RequestSampling { plan: sampler, entropy: 7 },
        0.0,
        crate::qwen_forward::original_serve_request::original_stop_tokens(eos),
    )
}

fn report_timing(stack: &OriginalServeStack<'_, '_>, label: &str, produced: usize) {
    let (prompt_ms, decode_ms) = stack.last_timing();
    let rate = if decode_ms > 0.0 { produced as f64 * 1e3 / decode_ms } else { 0.0 };
    eprintln!(
        "DBG timing {label}: prompt {prompt_ms:.1} ms, decode {decode_ms:.1} ms, produced {produced}, \
         decode {rate:.2} tok/s"
    );
    if let Some(stats) = stack.expert_tier_stats() {
        eprintln!("DBG timing {label}: {}", stats.describe());
    }
}

mod smoke_stack;
use smoke_stack::*;
mod smoke_conv;
mod smoke_long;
mod smoke_main;
use smoke_conv::*;
mod smoke_coverage;

#[test]
#[ignore = "one explicitly scheduled inherited KAR+MTP load and GPU; no live-owner overlap"]
fn original_serve_smoke_prompt_decode_mtp_verify_commit_reset_cancel_sample() {
    smoke_main::run();
}

/// Long-context smoke of the streamed INT8 KV (`--kv int8 --kv-resident N`): one greedy request over a prompt
/// far longer than the resident window, so the decode windows' selections are resolved from the pinned host
/// copy. A passcode is planted at the start and asked for at the end; the answer is REPORTED, not asserted
/// (it is a model-quality signal, not a KV invariant). Streaming is lossless: running this once with
/// `LELEKA_ORIGINAL_SERVE_KV_RESIDENT=0` (whole context resident) and once with 20480 must print identical
/// `long-smoke output ids` (one process per window: the window is fixed per process).
///
/// * `LELEKA_ORIGINAL_SERVE_LONG_SMOKE=yes`          explicit opt-in, plus the model inputs of the smoke above;
/// * `LELEKA_ORIGINAL_SERVE_LONG_TOKENS`             prompt length in tokens (default 40000), or a comma-separated
///   list served in order on one stack (each a prefix-filler prompt identical to a single-length run);
/// * `LELEKA_ORIGINAL_SERVE_KV_RESIDENT`             resident cells per QSA layer (default 20480; 0 = all);
/// * `LELEKA_ORIGINAL_SERVE_MAX_CONTEXT`             request ceiling (default 65536);
/// * `LELEKA_ORIGINAL_SERVE_LONG_MAX_NEW`            generated tokens (default 32);
/// * `LELEKA_ORIGINAL_SERVE_CAPACITY` / `_BUDGET_GIB` / `_RT_DIR` as above (capacity default 2048);
/// * the VRAM expert tier from `ExpertTierConfig::from_environment` (`_EXPERT_SLOTS` ...; off when unset);
/// * `LELEKA_ORIGINAL_SERVE_LONG_REPEAT`             serve the same request N times (default 1); every pass
///   prints its prompt-phase time (`long-smoke prefill`) and its output ids.
///
/// Run: `cargo test -p leleka-engine-qwen35-cuda --features cuda-driver -- --ignored --nocapture
/// original_serve_long_context`.
#[test]
#[ignore = "one explicitly scheduled inherited KAR+MTP load and GPU; long prompt"]
fn original_serve_long_context_streamed_kv_smoke() {
    smoke_long::run();
}

/// The conversation cache on the real model: a ONE-token prompt as the first request (the fresh-resolver trap),
/// then two chat requests where the second carries the first prompt, its greedy reply and a new user turn. The
/// second request must resume from the first one's last turn checkpoint (`reused > 0`) and produce exactly the
/// tokens of the same request read from the empty prompt (`forget_conversation`). Prints TTFT for both.
/// Extra inputs: `LELEKA_CONVERSATION_SYSTEM_REPEAT` (system prompt repetitions, default 120 = a root checkpoint
/// past 2048 tokens), `LELEKA_CONVERSATION_MAX_NEW` (default 48). `STRATA_CKPT_REREAD=1` turns every restore
/// into a re-read (the Original's check of the checkpoint). `LELEKA_CONVERSATION_CACHE=off` runs the same requests
/// with the cache off (the control: nothing is reused and the second read of B must repeat the first).
#[test]
#[ignore = "one explicitly scheduled inherited KAR+MTP load and GPU; no live-owner overlap"]
fn original_serve_conversation_smoke_resume_matches_a_full_read() {
    smoke_conv::run_resume();
}

/// Coverage of the conversation cache on the real model (`--prompt-cache-every` small so a ~4.8k-token prompt
/// takes periodic checkpoints). Every resumed request is compared token for token with the same request read
/// from the empty prompt (`forget_conversation`); every check prints a `CONV-CHECK name ok|FAIL` line and the
/// test fails at the end if any failed:
/// * determinism: chat A read cold twice in one process (`CONV-DET` lines also print A's tokens, so separate
///   processes can be compared);
/// * periodic: a prompt that diverges inside the system prompt past 4096 tokens resumes from the periodic
///   checkpoint;
/// * fallback: a follow-up that edits an earlier user turn (does NOT extend the previous prompt) falls back to
///   the root checkpoint, and an unrelated prompt starts empty;
/// * sampled: a seeded sampled follow-up resumed equals the same sampled request read from 0;
/// * cancel in decode, then the next request; cancel during the prefill, then the same prompt again.
/// `STRATA_CKPT_REREAD=1` turns every resume into a re-read (`reused` is then 0). `LELEKA_CONVERSATION_CACHE=off`
/// runs the same requests with the cache off (only the determinism and equality checks apply).
#[test]
#[ignore = "one explicitly scheduled inherited KAR+MTP load and GPU; no live-owner overlap"]
fn original_serve_conversation_coverage_smoke() {
    smoke_coverage::run();
}
