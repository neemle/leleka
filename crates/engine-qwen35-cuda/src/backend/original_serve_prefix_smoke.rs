//! Opt-in GPU measurement and proof of the cross-session prefix cache (`docs/prefix-cache.md`) on the real model.
//!
//! One process loads the pinned model once and serves a scripted workload of agent-shaped sessions, interleaved:
//! every session starts with the same system + tools + repository prefix, then has its own task and a growing history
//! of tool calls and tool outputs; the requests of the sessions alternate (`A1 B1 C1 A2 B2 C2 ...`) the way a pool of
//! agents behind one runtime does. Per request it prints one `PFX` line: prompt tokens, tokens reused, tokens read
//! again, TTFT (first committed round), prompt and decode milliseconds, decode rate, host memory.
//!
//! Inputs are the other serve smokes' (`LELEKA_STRA169_*`, `LELEKA_ORIGINAL_SERVE_*` incl. the expert tier) plus:
//! * `LELEKA_PFX_SMOKE=yes`            opt-in;
//! * `LELEKA_PFX_MODE`                 `legacy` (the conversation cache of the Original: 6 checkpoints, one live
//!                                     buffer) or `prefix` (the prefix cache; default). `off` = no cache at all;
//! * `LELEKA_PFX_SCENARIO`             `grid` (default: `SESSIONS` x `TURNS`, fixed sizes) or `agent` (a synthetic
//!                                     Codex-like trace: random interleaving, heavy-tailed tool outputs, growth from
//!                                     `START` to `END` tokens);
//! * `LELEKA_PFX_SHARED` (8000)        tokens of the common prefix; `_SESSIONS` (3); `_TURNS` (3) requests per session;
//!   `_START` (2000) private tokens of the first request; `_GROW` (2500) tokens added per turn (`grid`);
//!   `_END` (40000) total tokens of a session's last request (`agent`); `_MAX_NEW` (16);
//! * `LELEKA_PFX_VERIFY`               `none` | `last` (the last request of every session) | `every` (every request
//!                                     that was served from the cache): the same prompt is read again with the cache
//!                                     bypassed (a full read on the same chunk grid) and the greedy ids must be
//!                                     identical;
//! * `LELEKA_PFX_CANCEL=yes`           after the workload: a request cancelled during the prefill, one cancelled after
//!                                     the first round, then the same prompt served and verified;
//! * `LELEKA_PFX_MIB` (`auto` | N | 0) budget of the prefix cache; `LELEKA_PFX_BLOCK` block/grid tokens (0 = auto);
//! * `LELEKA_PFX_CAPACITY` (2048) prompt chunk; `LELEKA_ORIGINAL_SERVE_MAX_CONTEXT` (262144),
//!   `LELEKA_ORIGINAL_SERVE_KV_RESIDENT` (20480).
//!
//! * `LELEKA_PFX_LAPTOP=yes`           the laptop profile (docs/laptop-profile.md): the KAR archive as a read-only file
//!   (`LELEKA_LAPTOP_KAR_FILE`, else the sealed memfd), the routed experts mapped from the shard instead of copied into
//!   RAM, `LELEKA_LAPTOP_CPU_WORKERS` (7), the `auto` prefix budget of the laptop profile, `LELEKA_LAPTOP_CELLS` (a
//!   smaller process geometry).
//!
//! Run: `cargo test -p leleka-engine-qwen35-cuda -- --ignored --exact
//! backend::original_serve_prefix_smoke::original_serve_prefix_cache_smoke`.
use super::{
    Arc, AtomicBool, AtomicU64, BACKEND_API_VERSION, Backend, BackendCapabilities, BackendError, BackendIdentity,
    CacheCounts, Clock, ContractError, DeferredTail, Digest, Driver, Duration, ErrorCode, EvaluationMeasurement,
    EvaluationObserver, ExperimentalConfig, ExpertSource, FinishReason, GenerationEvent, GenerationRequest,
    GenerationSink, GenerationStream, GenerationTerminal, InferenceMode, InheritedKarArchive, InputBindingError,
    KarArchiveRef, KarExpertLevels, KarExpertSource, KarExpertSourceConfig, LOAD_CONFIG_VERSION, LoadedModel,
    MeasurementFailure, ModelBinding, ModelDescriptor, Mutex, Ordering, OriginalServeChoice, OriginalServeMode,
    OriginalServeOptions, PathBuf, PrefixCacheOptions, PrefixTail, Qwen4ExpArtifact, Qwen35Cuda, Qwen35CudaStart, Rc,
    Receiver, RecentIds, RuntimeConfig, SHARD0, SHARD1, Sha256, SupportedModelTuple, SyncSender, SystemClock,
    Tokenizer, Usage, VerifiedGgufFile, WindowWitness, config, probes, request,
};
#[cfg(feature = "preview-path")]
use super::{
    DenseWeightCache, Dimension, InputConstants, Instant, KarPleCache, MoeWeightCache, MtpDecoder, MtpWindowError,
    MtpWindowSpec, OutputStage, Position, QwenForward, QwenSession, ResidentConversations, ResidentPolicy,
    TargetStepProduct, TokenId, session,
};
use crate::qwen_forward::original_serve_stack::dbg_el;
use crate::qwen_forward::{
    original_serve_request::{ServeError, ServeRequest},
    original_serve_stack::{OriginalServeStack, PrefixBudget, PrefixConfig, StackConfig},
};
use std::env;

fn required_path(name: &str) -> PathBuf {
    env::var_os(name).map(PathBuf::from).unwrap_or_else(|| panic!("missing operator-owned smoke input {name}"))
}
fn number(name: &str, default: usize) -> usize {
    env::var(name).ok().map(|v| v.parse().unwrap_or_else(|_| panic!("{name} must be a count"))).unwrap_or(default)
}
fn text(name: &str, default: &str) -> String {
    env::var(name).unwrap_or_else(|_| default.to_owned())
}

/// A small deterministic generator (the workload must be identical across runs and modes).
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 11
    }
    fn unit(&mut self) -> f64 {
        (self.next() % 1_000_000) as f64 / 1_000_000.0
    }
}

fn mem_available_mib() -> u64 {
    crate::conversation::memory::available_memory().map_or(0, |b| b >> 20)
}
fn rss_mib() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| s.lines().find_map(|l| l.strip_prefix("VmRSS:")?.split_whitespace().next()?.parse::<u64>().ok()))
        .map_or(0, |kb| kb >> 10)
}

/// One line of deterministic code-like text.
fn code_line(a: u64, b: u64, c: u64, line: usize) -> String {
    let first = format!("    let v{b} = table[{a}].checked_add({c}).ok_or(Error::Overflow)?; // step {line}\n");
    let second = format!("    if v{b} > limit_{a} {{ return Err(Error::Range({b})); }}\n");
    first + &second
}
/// One line of deterministic log-like text.
fn log_line(a: u64, b: u64, c: u64, line: usize) -> String {
    format!(
        "[{:02}:{:02}:{:02}] worker-{b} ok job={c} bytes={} path=src/mod_{a}/file_{line}.rs\n",
        a % 24,
        b % 60,
        c % 60,
        a * 31 + c
    )
}

/// Deterministic text of `kind` encoded to exactly `tokens` ids (code-like or log-like lines).
fn filler(tokenizer: &Tokenizer, rng: &mut Rng, kind: u8, tokens: usize) -> Vec<u32> {
    let mut ids: Vec<u32> = Vec::with_capacity(tokens + 256);
    let mut line = 0usize;
    while ids.len() < tokens {
        let mut chunk = String::new();
        for _ in 0..24 {
            let (a, b, c) = (rng.next() % 997, rng.next() % 64, rng.next() % 9973);
            match kind {
                0 => chunk.push_str(&code_line(a, b, c, line)),
                _ => chunk.push_str(&log_line(a, b, c, line)),
            }
            line += 1;
        }
        ids.extend(tokenizer.encode(&chunk, false).expect("tokenization failed"));
    }
    ids.truncate(tokens);
    ids
}

struct Session {
    /// The prompt of the next request: everything so far (history + the assistant header).
    prompt: Vec<u32>,
    turn: usize,
}

/// What one request returned.
struct Served {
    tokens: Vec<i32>,
    ttft_ms: f64,
    total_ms: f64,
    prompt_ms: f64,
    decode_ms: f64,
    reused: usize,
}

/// The clock, the committed rounds and the cancel probes of one request.
struct Watch {
    started: std::time::Instant,
    first: std::cell::Cell<Option<f64>>,
    rounds: std::cell::Cell<usize>,
    probes: std::cell::Cell<usize>,
}
impl Watch {
    fn new() -> Watch {
        Watch {
            started: std::time::Instant::now(),
            first: std::cell::Cell::new(None),
            rounds: std::cell::Cell::new(0),
            probes: std::cell::Cell::new(0),
        }
    }
    fn on_round(&self) {
        if self.first.get().is_none() {
            self.first.set(Some(self.started.elapsed().as_secs_f64() * 1e3));
        }
        self.rounds.set(self.rounds.get() + 1);
    }
    fn should_cancel(&self, cancel_probes: Option<usize>, cancel_rounds: Option<usize>) -> bool {
        self.probes.set(self.probes.get() + 1);
        cancel_probes.is_some_and(|n| self.probes.get() >= n) || cancel_rounds.is_some_and(|n| self.rounds.get() >= n)
    }
}

fn served_from(stack: &OriginalServeStack<'_, '_>, watch: &Watch, tokens: Vec<i32>) -> Served {
    let (prompt_ms, decode_ms) = stack.last_timing();
    Served {
        tokens,
        ttft_ms: watch.first.get().unwrap_or(f64::NAN),
        total_ms: watch.started.elapsed().as_secs_f64() * 1e3,
        prompt_ms,
        decode_ms,
        reused: stack.reused_tokens(),
    }
}

/// When a request is cancelled: at its n-th cancellation probe, or after its n-th round.
#[derive(Clone, Copy)]
struct CancelAt {
    probes: Option<usize>,
    rounds: Option<usize>,
}

fn serve_one(
    stack: &mut OriginalServeStack<'_, '_>,
    prompt: &[u32],
    max_new: usize,
    eos: u32,
    cancel: CancelAt,
) -> Result<Served, ServeError> {
    let CancelAt { probes: cancel_probes, rounds: cancel_rounds } = cancel;
    let request = ServeRequest::greedy(prompt.iter().map(|&t| t as i32).collect(), max_new, 7, 0.0, vec![eos as i32]);
    let watch = Watch::new();
    let mut tokens = Vec::new();
    let outcome = stack.serve(
        &request,
        &mut |round| {
            watch.on_round();
            tokens.extend_from_slice(round);
            Ok(())
        },
        &mut || watch.should_cancel(cancel_probes, cancel_rounds),
    )?;
    assert_eq!(outcome.produced, tokens.len());
    Ok(served_from(stack, &watch, tokens))
}

fn ids(tokens: &[i32]) -> String {
    tokens.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(",")
}

mod extras;
mod run;
mod workload;

#[test]
#[ignore = "one explicitly scheduled inherited KAR+MTP load and GPU; long prompts"]
fn original_serve_prefix_cache_smoke() {
    run::run();
}
