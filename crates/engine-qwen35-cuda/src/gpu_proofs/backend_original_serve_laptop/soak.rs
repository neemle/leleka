//! The serving passes of the laptop bench: the sequence, the soak limits and the per-request reports.
use super::{
    Arc, AtomicBool, AtomicU64, BACKEND_API_VERSION, Backend, BackendCapabilities, BackendError, BackendIdentity,
    CacheCounts, Clock, ContractError, DeferredTail, Digest, Driver, Duration, ErrorCode, EvaluationMeasurement,
    EvaluationObserver, ExperimentalConfig, ExpertSource, FinishReason, GenerationEvent, GenerationRequest,
    GenerationSink, GenerationStream, GenerationTerminal, InferenceMode, InheritedKarArchive, InputBindingError,
    KarArchiveRef, KarExpertLevels, KarExpertSource, KarExpertSourceConfig, LOAD_CONFIG_VERSION, LoadedModel,
    MeasurementFailure, ModelBinding, ModelDescriptor, Mutex, Ordering, OriginalServeChoice, OriginalServeMode,
    OriginalServeOptions, OriginalServeStack, PathBuf, Plan, PrefixCacheOptions, PrefixTail, Qwen4ExpArtifact,
    Qwen35Cuda, Qwen35CudaStart, Rc, Receiver, RecentIds, RuntimeConfig, ServeError, ServeOutcome, ServeRequest,
    Sha256, StackConfig, SupportedModelTuple, SyncSender, SystemClock, Tokenizer, Usage, VerifiedGgufFile,
    WindowWitness, elapsed, env, laptop_request, memory_line, request, soak,
};
#[cfg(feature = "preview-path")]
use super::{
    DenseWeightCache, Dimension, InputConstants, Instant, KarPleCache, MoeWeightCache, MtpDecoder, MtpWindowError,
    MtpWindowSpec, OutputStage, Position, QwenForward, QwenSession, ResidentConversations, ResidentPolicy,
    TargetStepProduct, TokenId,
};

/// The serving sequence and the soak limits.
pub(super) struct Soak {
    pub(super) sequence: Vec<usize>,
    pub(super) soak_s: f64,
    pub(super) skip_failed: bool,
}

pub(super) fn soak_settings(prompt_count: usize) -> Soak {
    let sequence: Vec<usize> = env::var("LELEKA_LAPTOP_SEQUENCE")
        .map(|v| v.split(',').map(|t| t.trim().parse().expect("LELEKA_LAPTOP_SEQUENCE: indices")).collect())
        .unwrap_or_else(|_| (0..prompt_count).collect());
    assert!(sequence.iter().all(|&i| i < prompt_count), "LELEKA_LAPTOP_SEQUENCE index out of range");
    let soak_s: f64 =
        env::var("LELEKA_LAPTOP_SOAK_S").ok().map(|v| v.parse().expect("LELEKA_LAPTOP_SOAK_S")).unwrap_or(0.0);
    let skip_failed = env::var("LELEKA_LAPTOP_SKIP_FAILED").is_ok_and(|v| v == "1");
    Soak { sequence, soak_s, skip_failed }
}

/// Progress of the serving passes.
pub(super) struct SoakRun {
    pub(super) served_from: std::time::Instant,
    pub(super) done_requests: usize,
}

/// The wall times of one request in milliseconds: time to the first round, the whole request, and the stack's
/// own prompt and decode phases.
pub(super) struct RequestTimes {
    pub(super) ttft: f64,
    pub(super) total: f64,
    pub(super) prompt_ms: f64,
    pub(super) decode_ms: f64,
}

/// The `LAPTOP request` line of one served request.
pub(super) fn request_line(
    (index, pass): (usize, usize),
    (prompt_len, out_len, rounds): (usize, usize, usize),
    times: &RequestTimes,
    run: &SoakRun,
) -> String {
    let RequestTimes { ttft, total, prompt_ms, decode_ms } = *times;
    let prefill = if prompt_ms > 0.0 { prompt_len as f64 * 1e3 / prompt_ms } else { 0.0 };
    let decode = if decode_ms > 0.0 { out_len as f64 * 1e3 / decode_ms } else { 0.0 };
    format!(
        "LAPTOP request p{} pass={pass} prompt={} produced={} rounds={} \
         ttft_ms={ttft:.1} prompt_ms={prompt_ms:.1}                         \
         decode_ms={decode_ms:.1} total_ms={total:.1} prefill_tok_s={prefill:.1} decode_tok_s={decode:.2} t={:.1}; {}",
        index + 1,
        prompt_len,
        out_len,
        rounds,
        run.served_from.elapsed().as_secs_f64(),
        memory_line()
    )
}

/// Serve `request`, collecting its tokens and the wall times (the stack's phase times are read after the serve).
pub(super) fn serve_timed(
    stack: &mut OriginalServeStack<'_, '_>,
    request: &ServeRequest,
) -> (Result<ServeOutcome, ServeError>, Vec<i32>, RequestTimes) {
    let mut out = Vec::new();
    let begun = std::time::Instant::now();
    let mut first = None;
    let served = stack.serve(
        request,
        &mut |round| {
            if first.is_none() {
                first = Some(begun.elapsed());
            }
            out.extend_from_slice(round);
            Ok(())
        },
        &mut || false,
    );
    let total = begun.elapsed().as_secs_f64() * 1e3;
    let ttft = first.map_or(total, |d| d.as_secs_f64() * 1e3);
    let (prompt_ms, decode_ms) = stack.last_timing();
    (served, out, RequestTimes { ttft, total, prompt_ms, decode_ms })
}

/// The tier line of a served request and, on the first pass, its output IDs.
pub(super) fn report_tier_and_output(stack: &OriginalServeStack<'_, '_>, (index, pass): (usize, usize), out: &[i32]) {
    if let Some(stats) = stack.expert_tier_stats() {
        eprintln!("LAPTOP tier p{} pass={pass}: {}", index + 1, stats.describe());
    }
    if pass == 0 {
        let line = out.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(",");
        eprintln!("LAPTOP output p{}: {line}", index + 1);
    }
}

/// Serve prompt `index` of `pass`; false when a failed request ended the soak (`LELEKA_LAPTOP_SKIP_FAILED=1`).
pub(super) fn serve_index(
    stack: &mut OriginalServeStack<'_, '_>,
    (index, pass): (usize, usize),
    (ids, plan, soak): (&[i32], &Plan, &Soak),
    run: &mut SoakRun,
) -> bool {
    let request = laptop_request(ids.to_vec(), plan);
    let (served, out, times) = serve_timed(stack, &request);
    match served {
        Ok(outcome) => {
            run.done_requests += 1;
            let counts = (ids.len(), out.len(), outcome.rounds);
            eprintln!("{}", request_line((index, pass), counts, &times, run));
            report_tier_and_output(stack, (index, pass), &out);
            true
        }
        Err(e) if soak.skip_failed => {
            let done = run.done_requests;
            eprintln!(
                "LAPTOP failed p{} pass={pass} after {done} requests: {e:?} health={:?}; {}",
                index + 1,
                stack.health(),
                memory_line()
            );
            false
        }
        Err(e) => panic!("request p{} pass {pass} failed: {e:?} health={:?}", index + 1, stack.health()),
    }
}

/// Serve the sequence `repeat` times, then keep going until the soak time has passed (at a request boundary).
pub(super) fn serve_passes(
    stack: &mut OriginalServeStack<'_, '_>,
    prompts: &[Vec<i32>],
    plan: &Plan,
    soak: &Soak,
) -> SoakRun {
    let mut run = SoakRun { served_from: std::time::Instant::now(), done_requests: 0 };
    'passes: for pass in 0.. {
        if pass >= plan.repeat && (soak.soak_s <= 0.0 || run.served_from.elapsed().as_secs_f64() >= soak.soak_s) {
            break;
        }
        for &index in &soak.sequence {
            if pass >= plan.repeat && run.served_from.elapsed().as_secs_f64() >= soak.soak_s {
                break 'passes;
            }
            if !serve_index(stack, (index, pass), (&prompts[index], plan, soak), &mut run) {
                break 'passes;
            }
        }
    }
    run
}
