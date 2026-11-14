//! One pass of an arm over the captured requests: every recorded prompt served greedily with the recorded output
//! length as the budget, and what it printed.
use super::load::number;
use super::{
    Arc, AtomicBool, AtomicU64, BACKEND_API_VERSION, Backend, BackendCapabilities, BackendError, BackendIdentity,
    CacheCounts, Clock, ContractError, DeferredTail, Digest, Driver, ErrorCode, EvaluationMeasurement,
    EvaluationObserver, ExperimentalConfig, ExpertSource, FinishReason, GenerationEvent, GenerationRequest,
    GenerationSink, GenerationStream, GenerationTerminal, InferenceMode, InheritedKarArchive, InputBindingError,
    KarArchiveRef, KarExpertLevels, KarExpertSource, KarExpertSourceConfig, LOAD_CONFIG_VERSION, LoadedModel,
    MeasurementFailure, ModelBinding, ModelDescriptor, Mutex, Ordering, OriginalServeChoice, OriginalServeMode,
    OriginalServeOptions, OriginalServeStack, PathBuf, PrefixBudget, PrefixCacheOptions, PrefixConfig, PrefixTail,
    Qwen4ExpArtifact, Qwen35Cuda, Qwen35CudaStart, Rc, Receiver, RecentIds, RuntimeConfig, ServeError, ServeRequest,
    Sha256, StackConfig, SupportedModelTuple, SyncSender, SystemClock, Tokenizer, Usage, VerifiedGgufFile,
    WindowWitness, env, load, pass, request,
};
#[cfg(feature = "preview-path")]
use super::{
    DenseWeightCache, Dimension, InputConstants, Instant, KarPleCache, MoeWeightCache, MtpDecoder, MtpWindowError,
    MtpWindowSpec, OutputStage, Position, QwenForward, QwenSession, ResidentConversations, ResidentPolicy,
    TargetStepProduct, TokenId,
};
use crate::qwen_forward::original_serve_engine::ServeOutcome;
use std::time::Duration;

/// What the requests of a pass added up to.
#[derive(Default)]
struct Sums {
    tokens: usize,
    decode_ms: f64,
    rounds_total: usize,
    prefill_tokens: usize,
    prefill_ms: f64,
}
/// A captured request: the prompt, the recorded reply and the decode budget.
struct Capture {
    prompt: Vec<i32>,
    recorded: Vec<i32>,
    max_new: usize,
    greedy: bool,
}
fn read_capture(file: &std::path::Path) -> Capture {
    let doc: serde_json::Value =
        serde_json::from_slice(&std::fs::read(file).expect("capture unreadable")).expect("capture is not JSON");
    let ids = |key: &str| -> Vec<i32> {
        doc[key].as_array().expect("ids").iter().map(|v| v.as_i64().expect("id") as i32).collect()
    };
    let (prompt, recorded) = (ids("prompt_ids"), ids("generated_ids"));
    let max_new = recorded
        .len()
        .clamp(1, doc["max_new"].as_u64().unwrap_or(4096) as usize)
        .min(number("LELEKA_REPLAY_MAX_NEW", usize::MAX));
    let greedy = doc["temperature_milli"].as_u64() == Some(0)
        && doc["repetition_penalty_micro"].as_u64().is_none_or(|v| v == 1_000_000 || v == 0);
    Capture { prompt, recorded, max_new, greedy }
}
/// The decoded tokens, the time to the first round and the total time of one request.
struct Timed {
    out: Vec<i32>,
    first: Option<Duration>,
    total: Duration,
    served: Result<ServeOutcome, ServeError>,
}
fn serve_timed(stack: &mut OriginalServeStack<'_, '_>, capture: &Capture, min_p: f32, eos: u32) -> Timed {
    let started = std::time::Instant::now();
    let mut first: Option<Duration> = None;
    let mut out: Vec<i32> = Vec::new();
    let request = ServeRequest::greedy(
        capture.prompt.clone(),
        capture.max_new,
        7,
        stack.spec_arm_min_p().unwrap_or(min_p),
        vec![eos as i32],
    );
    let served = stack.serve(
        &request,
        &mut |round| {
            if first.is_none() {
                first = Some(started.elapsed());
            }
            out.extend_from_slice(round);
            Ok(())
        },
        &mut || false,
    );
    Timed { out, first, total: started.elapsed(), served }
}
/// One `REPLAY-OUT` line per request, to compare arms token for token.
fn write_out(label: &str, n: usize, out: &[i32]) {
    if let Some(path) = env::var_os("LELEKA_REPLAY_OUT") {
        use std::io::Write;
        let line = format!(
            "REPLAY-OUT arm={label} #{n} {}\n",
            out.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(",")
        );
        let _ = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .and_then(|mut f| f.write_all(line.as_bytes()));
    }
}
/// The identity of one request of a pass.
struct Which<'a> {
    n: usize,
    pass_no: usize,
    pass_label: &'a str,
    file: &'a std::path::Path,
}
fn print_marks(stack: &OriginalServeStack<'_, '_>, n: usize, prompt_len: usize, reused: usize, ttft: Duration) {
    let m = stack.ttft_marks();
    eprintln!(
        "REPLAY-MARKS #{n} prompt={prompt_len} reprefill={} ttft_ms={:.1} resumed={:.1} prefilled={:.1} \
         assembled={:.1} first_round={:.1} (stages: resume {:.1}, prefill {:.1}, assemble {:.1}, first round {:.1})",
        prompt_len.saturating_sub(reused),
        ttft.as_secs_f64() * 1e3,
        m[0],
        m[1],
        m[2],
        m[3],
        m[0],
        m[1] - m[0],
        m[2] - m[1],
        m[3] - m[2]
    );
}
/// The pass line of a request that was served.
fn print_request(
    stack: &OriginalServeStack<'_, '_>,
    which: &Which<'_>,
    capture: &Capture,
    timed: &Timed,
    rounds: usize,
) {
    let (reused, ttft) = (stack.reused_tokens(), timed.first.unwrap_or(timed.total));
    let decode = (timed.total - ttft).as_secs_f64() * 1e3;
    let out = &timed.out;
    let agree = out.iter().zip(&capture.recorded).take_while(|(a, b)| a == b).count();
    let (p_ms, d_ms) = stack.last_timing();
    let prompt_len = capture.prompt.len();
    eprintln!(
        "REPLAY #{} pass={} {} arm={} file={} prompt={prompt_len} reused={reused} reprefill={} ttft_ms={:.1} \
         produced={} rounds={rounds} tok_per_round={:.2} decode_ms={decode:.1} decode_tok_s={:.1} \
         engine_prompt_ms={p_ms:.1} engine_decode_ms={d_ms:.1} agree={agree}/{}",
        which.n,
        which.pass_no,
        which.pass_label,
        stack.spec_arm(),
        which.file.file_name().and_then(|f| f.to_str()).unwrap_or("?"),
        prompt_len.saturating_sub(reused),
        ttft.as_secs_f64() * 1e3,
        out.len(),
        out.len() as f64 / rounds.max(1) as f64,
        if decode > 0.0 { out.len().saturating_sub(1) as f64 * 1e3 / decode } else { 0.0 },
        capture.recorded.len()
    );
}
/// The arm of this pass, and its own `+tailN` route tail skip.
fn select_arm(stack: &mut OriginalServeStack<'_, '_>, arm: &str, spec_arms: &[String]) {
    assert!(stack.select_spec_arm(arm), "unknown spec arm {arm}");
    // `+tailN` in an arm label (`adaptive@0+tail7`): the experimental route tail skip of this pass
    // (docs/upstream-port-plan.md 3.1); without it the environment decides
    if spec_arms.iter().any(|a| a.contains("+tail")) {
        let tail = arm
            .split('+')
            .skip(1)
            .find_map(|f| f.strip_prefix("tail"))
            .map(|n| n.parse::<u32>().expect("arm flag +tailN"));
        crate::qwen_forward::original_serve_residency::set_tail_skip_arm(tail);
    }
}
/// What every pass of one arm shares.
pub(super) struct Replay<'a> {
    pub(super) files: &'a [PathBuf],
    pub(super) eos: u32,
    /// LELEKA_REPLAY_FORCE=1: every request decodes along its RECORDED tokens (teacher forcing, `quality_force`).
    pub(super) force: bool,
    pub(super) min_p: f32,
    pub(super) arm_index: usize,
    pub(super) label: &'a str,
}
impl Replay<'_> {
    /// With teacher forcing the request decodes along its recorded tokens.
    fn begin_forced(&self, n: usize, capture: &Capture) {
        crate::qwen_forward::quality_force::set(
            self.force.then(|| capture.prompt.iter().copied().chain(capture.recorded.iter().copied()).collect()),
        );
        if self.force {
            eprintln!("DBG corpus {n} pass={} begin forced=true", self.arm_index);
        }
    }
    /// Serves request `which.n`, prints it and adds it to `sums`.
    fn request(&self, stack: &mut OriginalServeStack<'_, '_>, which: &Which<'_>, sums: &mut Sums) {
        let n = which.n;
        let capture = read_capture(which.file);
        if !capture.greedy {
            eprintln!("REPLAY #{n}: recorded sampling is not greedy; replayed greedily");
        }
        self.begin_forced(n, &capture);
        let timed = serve_timed(stack, &capture, self.min_p, self.eos);
        if self.force {
            crate::qwen_forward::quality_force::set(None);
        }
        let outcome = match &timed.served {
            Ok(outcome) => *outcome,
            Err(e) => {
                eprintln!("REPLAY #{n} FAILED {e:?} health={:?}", stack.health());
                return;
            }
        };
        write_out(self.label, n, &timed.out);
        let reused = stack.reused_tokens();
        print_marks(stack, n, capture.prompt.len(), reused, timed.first.unwrap_or(timed.total));
        print_request(stack, which, &capture, &timed, outcome.rounds);
        add(sums, &capture, &timed, outcome.rounds, reused);
        if let Some(stats) = stack.expert_tier_stats() {
            eprintln!("REPLAY #{n} {}", stats.describe());
        }
    }
    pub(super) fn pass(
        &self,
        stack: &mut OriginalServeStack<'_, '_>,
        (pass_no, pass_label): (usize, &str),
        arm: Option<&str>,
        spec_arms: &[String],
    ) {
        if let Some(arm) = arm {
            select_arm(stack, arm, spec_arms);
        }
        let mut sums = Sums::default();
        for (n, file) in self.files.iter().enumerate() {
            self.request(stack, &Which { n, pass_no, pass_label, file }, &mut sums);
        }
        crate::qwen_forward::quality_force::set(None);
        eprintln!(
            "REPLAY PASS {pass_no} {pass_label} arm={} requests={} weighted_decode_tok_s={:.2} \
             (tokens {} / decode {:.1} s) rounds={} reprefilled_tokens={} sum_ttft_s={:.1}",
            stack.spec_arm(),
            self.files.len(),
            if sums.decode_ms > 0.0 { sums.tokens as f64 * 1e3 / sums.decode_ms } else { 0.0 },
            sums.tokens,
            sums.decode_ms / 1e3,
            sums.rounds_total,
            sums.prefill_tokens,
            sums.prefill_ms / 1e3
        );
    }
}
/// Adds a served request to the sums of its pass.
fn add(sums: &mut Sums, capture: &Capture, timed: &Timed, rounds: usize, reused: usize) {
    let ttft = timed.first.unwrap_or(timed.total);
    sums.tokens += timed.out.len().saturating_sub(1);
    sums.decode_ms += (timed.total - ttft).as_secs_f64() * 1e3;
    sums.rounds_total += rounds;
    sums.prefill_tokens += capture.prompt.len().saturating_sub(reused);
    sums.prefill_ms += ttft.as_secs_f64() * 1e3;
}
