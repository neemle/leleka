//! Opt-in GPU measurement of the memory governor on the real model (`docs/memory-safety.md`): the allocation inventory
//! and the load ledger at idle, after a long request and with the prefix cache full; a soak of mixed requests (cancels,
//! refusals, long prompts, prefix-cache churn) judged flat after warm-up; and the shed path (prefix cache evicted,
//! requests refused, budget restored) driven by floors moved next to the memory the host has now, so the real limit is
//! never approached.
//!
//! Same model inputs as the other serve smokes (`LELEKA_STRA169_*`, `LELEKA_ORIGINAL_SERVE_*`), plus:
//! * `LELEKA_MEM_SMOKE=yes`                  opt-in;
//! * `LELEKA_MEM_SCENARIO`                   `inventory` (default) | `soak` | `shed` | `reader`;
//! * `LELEKA_MEM_EXPERTS`                    `mapped` (default: file-mapped experts, MemAvailable stays high) |
//!   `resident`;
//! * `LELEKA_MEM_PREFIX_MIB`                 prefix-cache budget (`auto` | MiB; default 4096);
//! * `LELEKA_MEM_ABORT_GIB`                  abort the process (panic) when MemAvailable falls below this (default 15);
//! * inventory: `LELEKA_MEM_TOKENS` (comma list, default 180000), `LELEKA_MEM_FILL_TOKENS` (default 20000) /
//!   `LELEKA_MEM_FILL_MAX` (80);
//! * soak: `LELEKA_MEM_REQUESTS` (220), `LELEKA_MEM_BIG` (comma list of big prompt sizes, default 100000,180000),
//!   `LELEKA_MEM_BIG_EVERY` (55), `LELEKA_MEM_SESSIONS` (6), `LELEKA_MEM_WARMUP` (30);
//! * reader: `LELEKA_MEM_READER_FILE` (a big file, e.g. the KAR archive), `_GIB` (40), `_REQS` (6), `_NEW` (96 tokens);
//! * leak: `LELEKA_MEM_LEAK_SECS` (10800), `_SAMPLE_S` (30), `_WARMUP_PCT` (25), `_TSV` (file), `LELEKA_MEM_SESSIONS`
//!   (8), `_SESSION_CAP` (40000), `_BIG`, `_BIG_EVERY` (120);
//! * shed: `LELEKA_MEM_SOFT_BELOW_MIB` / `_HARD_BELOW_MIB` (floors this far below the MemAvailable at start, 1536 /
//!   3072), `LELEKA_MEM_BALLAST_MIB` (3584).
//!
//! Output lines: `MEM-REPORT <tag> <json>` (the governor's full report), `MEM-CENSUS <json>`, `MEM-SOAK ...`, `MEM-SHED
//! ...`, `MEM-RESULT`.
use super::{
    Arc, AtomicBool, AtomicU64, BACKEND_API_VERSION, Backend, BackendCapabilities, BackendError, BackendIdentity,
    CacheCounts, Clock, ContractError, DeferredTail, Digest, Driver, Duration, ErrorCode, EvaluationMeasurement,
    EvaluationObserver, ExperimentalConfig, ExpertSource, FinishReason, GenerationEvent, GenerationRequest,
    GenerationSink, GenerationStream, GenerationTerminal, InferenceMode, InheritedKarArchive, InputBindingError,
    KarArchiveRef, KarExpertLevels, KarExpertSource, KarExpertSourceConfig, LOAD_CONFIG_VERSION, LoadedModel,
    MeasurementFailure, ModelBinding, ModelDescriptor, Mutex, Ordering, OriginalServeChoice, OriginalServeMode,
    OriginalServeOptions, PathBuf, PrefixCacheOptions, PrefixTail, Qwen4ExpArtifact, Qwen35Cuda, Qwen35CudaStart, Rc,
    Receiver, RecentIds, RuntimeConfig, SHARD0, SHARD1, Sha256, SupportedModelTuple, SyncSender, SystemClock,
    Tokenizer, Usage, VerifiedGgufFile, WindowWitness, config, probes, spawn, thread,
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
use leleka_memory::census::{Census, Tolerances, check_flat};
use leleka_memory::{Admission, Governor, Level, RequestShape};
use leleka_memory_os::HostProc;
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
fn list(name: &str, default: &str) -> Vec<usize> {
    text(name, default)
        .split(',')
        .filter(|s| !s.trim().is_empty())
        .map(|t| t.trim().parse().unwrap_or_else(|_| panic!("{name} must be counts")))
        .collect()
}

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

/// Deterministic text of `kind` encoded to exactly `tokens` ids.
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

/// While set, a request does not stop at EOS (the reader scenario measures a fixed number of decoded tokens).
static NO_STOP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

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
) -> Result<(Vec<i32>, f64, f64, usize), ServeError> {
    let CancelAt { probes: cancel_probes, rounds: cancel_rounds } = cancel;
    let stops = if NO_STOP.load(std::sync::atomic::Ordering::Relaxed) { Vec::new() } else { vec![eos as i32] };
    let request = ServeRequest::greedy(prompt.iter().map(|&t| t as i32).collect(), max_new, 7, 0.0, stops);
    let rounds = std::cell::Cell::new(0usize);
    let probes = std::cell::Cell::new(0usize);
    let mut tokens = Vec::new();
    stack.serve(
        &request,
        &mut |round| {
            rounds.set(rounds.get() + 1);
            tokens.extend_from_slice(round);
            Ok(())
        },
        &mut || {
            probes.set(probes.get() + 1);
            cancel_probes.is_some_and(|n| probes.get() >= n) || cancel_rounds.is_some_and(|n| rounds.get() >= n)
        },
    )?;
    let (prompt_ms, decode_ms) = stack.last_timing();
    Ok((tokens, prompt_ms, decode_ms, stack.reused_tokens()))
}

fn census(context: &leleka_cuda_driver::Context<'_>) -> Census {
    let c = Census::take(&HostProc::default());
    match context.memory_info() {
        Ok((free, total)) => c.with_device((total - free) as u64, context.allocated_bytes() as u64),
        Err(_) => c,
    }
}

/// Abort (never go on) when the host is short of memory: the operator's rule for this server.
fn guard(floor_gib: u64, what: &str) {
    if let Some(avail) = crate::conversation::memory::available_memory() {
        assert!(
            avail >= floor_gib << 30,
            "ABORT {what}: MemAvailable {} MiB is below the {floor_gib} GiB guard",
            avail >> 20
        );
    }
}

fn print_report(tag: &str) {
    if let Some(text) = crate::memory_governor::report() {
        eprintln!("MEM-REPORT {tag} {text}");
    }
    if let Some(g) = Governor::global() {
        eprintln!("MEM-TABLE {tag}\n{}", g.inventory().table());
        eprintln!("MEM-LEDGER {tag}\n{}", g.ledger().table());
    }
}

mod load;
use load::*;
mod inventory;
mod leak;
mod probe;
mod reader;
mod shed;
mod soak;
mod traffic;

#[test]
#[ignore = "one explicitly scheduled inherited KAR+MTP load and GPU; long prompts"]
fn original_serve_memory_smoke() {
    load::run();
}

/// Model-free: guard the real sealed KAR memfd of the holder (no model, no GPU), report the lock decision and the
/// memfd's swap for `LELEKA_MEM_PROBE_SECS` seconds. Run it next to a competing page-cache reader to see whether
/// the archive stays resident.
#[test]
#[ignore = "needs the holder's inherited sealed KAR descriptor (LELEKA_STRA169_KAR_FD)"]
fn memory_archive_guard_probe() {
    probe::run();
}
