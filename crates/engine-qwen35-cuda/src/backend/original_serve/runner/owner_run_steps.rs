//! The steps of the Original owner loop `run`: open and report the stack, admit and serve a generate command,
//! sweep idle sessions and close everything; early exits stay in `run`.

use super::{
    ActiveGuard, AtomicBool, BackendError, ClientLink, DeferredTail, ErrorCode, GenerationFailure, GenerationRequest,
    GenerationSink, GenerationTerminal, IdleSweep, LoadPhase, LoadedModel, ModelBinding, Ordering,
    OriginalServeOptions, OriginalServeStack, PathBuf, QUEUE, Rc, Reply, RequestToServe, Shared, SystemClock,
    TokenVocabulary, Tokenizer, context_fits, emit_terminal, exhausted, generate, invalid, load_failure, meta_facts,
    open_error, prepare_prompt, publish_prefix_summary, stack_config, unavailable,
};
use leleka_backend_api::GenerationStream;
use leleka_cuda_driver::Context;
use leleka_memory::MemoryServices;
use std::sync::Arc;

type Stack<'a, 'ctx> = OriginalServeStack<'a, 'ctx>;

/// The model as the start-up report records it: the digest of its artifact and the files it was read from.
#[derive(Clone, Copy)]
pub(super) struct RecordedModel<'a> {
    pub(super) artifact_digest: &'a str,
    pub(super) files: &'a [PathBuf],
}

/// Open the stack over the binding, with the start-up report before it. Returns the stack and its worker count.
pub(super) fn open_run_stack<'a, 'ctx>(
    binding: &'a ModelBinding,
    context: &'ctx Rc<Context<'ctx>>,
    (options, context_tokens): (&OriginalServeOptions, u32),
    model: RecordedModel<'_>,
    memory: &MemoryServices,
) -> Result<(Stack<'a, 'ctx>, i32), BackendError> {
    let RecordedModel { artifact_digest, files: model_files } = model;
    let config = stack_config(options, context_tokens, (memory, binding.settings()))?;
    let workers = config.cpu_workers;
    // STRA-325: build id, recorded model digest and effective tuning, once, before the stack opens (operator log only;
    // reads nothing the stack uses)
    crate::serve_meta::emit(&crate::serve_meta::startup_lines(
        &crate::serve_meta::BuildInfo::current(),
        &crate::serve_meta::ProfileInfo::from_settings(binding.settings()),
        &crate::serve_meta::ModelInfo::recorded(artifact_digest, model_files),
        &meta_facts(&config, options, context_tokens),
    ));
    let stack = OriginalServeStack::open(binding, context.as_ref(), Rc::clone(context), config).map_err(|failure| {
        use std::io::Write;
        let _ = writeln!(std::io::stderr().lock(), "leleka-serve open: {}", failure.describe());
        load_failure(LoadPhase::OriginalStack, open_error(&failure))
    })?;
    Ok((stack, workers))
}

/// The cache line of the start-up report: the prefix cache's state right after the open.
pub(super) fn emit_cache_line(stack: &Stack<'_, '_>) {
    let facts = match stack.prefix_summary(0) {
        Some(summary) => crate::serve_meta::CacheFacts {
            prefix_on: true,
            prefix_entries: summary.nodes,
            prefix_blocks: summary.blocks,
            prefix_used_bytes: summary.used_bytes,
            prefix_budget_bytes: summary.budget_bytes,
        },
        None => crate::serve_meta::CacheFacts {
            prefix_on: false,
            prefix_entries: 0,
            prefix_blocks: 0,
            prefix_used_bytes: 0,
            prefix_budget_bytes: 0,
        },
    };
    crate::serve_meta::emit(&[crate::serve_meta::cache_line(&facts)]);
}

/// The first release (right after the expert bank was copied) cannot see what the stack open reads next: the dense
/// tensors of shard 0 and the
/// MTP pack go through the page cache (4-5 GiB measured at idle on the 5090), and the resident copies are in the
/// engine's own memory. Give
/// those pages back too, so that no model byte is held twice (clean pages only, POSIX_FADV_DONTNEED, never
/// drop_caches; best effort).
#[cfg(target_os = "linux")]
pub(super) fn drop_model_page_cache(memory: &MemoryServices, options: &OriginalServeOptions, model_files: &[PathBuf]) {
    if options.expert_source == crate::backend::ExpertSource::Resident {
        let mut files: Vec<PathBuf> = model_files.to_vec();
        if let Some(dir) = options.mtp_rt_directory.as_ref() {
            files.extend(["experts.bin", "dense.bin"].map(|name| dir.join(name)));
        }
        let paths: Vec<&std::path::Path> = files.iter().map(PathBuf::as_path).collect();
        crate::memory_governor::drop_file_cache(memory, &paths);
    }
}

/// Close what a failed hand-over leaves behind: the stack, then (when this is the last holder) the context.
pub(super) fn abandon_stack(stack: &mut Option<Stack<'_, '_>>) {
    if let Some(stack) = stack.take() {
        let _ = stack.close();
    }
}

/// Sessions idle past the retention time give their host memory back.
pub(super) fn sweep_idle(
    stack: &mut Option<Stack<'_, '_>>,
    sweep: &mut IdleSweep,
    clock: &SystemClock,
    shared: &Shared,
) {
    if sweep.due(clock)
        && let Some(owner) = stack.as_mut()
    {
        let expired = owner.prefix_expire_idle();
        if expired > 0 {
            use std::io::Write;
            let _ = writeln!(
                std::io::stderr().lock(),
                "leleka-serve prefix retention: expired {expired} idle checkpoint(s); {}",
                owner.prefix_metrics().unwrap_or_default()
            );
            publish_prefix_summary(owner, shared);
        }
    }
}

/// What a generate command reads besides the stack: the loaded model, the tokenizer and the shared flags.
pub(super) struct GenerateEnv<'r> {
    pub(super) shared: &'r Shared,
    pub(super) tokenizer: &'r Tokenizer,
    pub(super) eos: u32,
    pub(super) loaded: &'r LoadedModel,
    pub(super) clock: &'r SystemClock,
    pub(super) spec_min_p: f32,
    pub(super) context_tokens: u32,
    pub(super) memory: &'r MemoryServices,
    /// The operator settings of the loaded binding.
    pub(super) settings: &'r crate::settings::Settings,
    /// The tier counters the previous request left (see `RequestToServe::previous_tier`).
    pub(super) previous_tier: &'r std::cell::RefCell<Option<leleka_memory::telemetry::TierCounters>>,
}

impl<'r> GenerateEnv<'r> {
    /// The client side of a request over this environment: its stream and stop flag, the shared flags and the clock.
    fn client_link<'x>(&'x self, sink: &'x GenerationSink, cancel: &'x AtomicBool) -> ClientLink<'x, SystemClock> {
        ClientLink { sink, cancel, shared: self.shared, clock: self.clock }
    }
    /// The request as the engine must serve it over this environment.
    fn to_serve<'x>(&'x self, request: &'x GenerationRequest, prompt: &'x [u32]) -> RequestToServe<'x> {
        let (spec_min_p, settings, previous_tier) = (self.spec_min_p, self.settings, self.previous_tier);
        RequestToServe { request, prompt, spec_min_p, settings, previous_tier }
    }
    /// The token vocabulary of the loaded model: its tokenizer and end-of-reply id.
    fn vocabulary(&self) -> TokenVocabulary<'_> {
        TokenVocabulary { tokenizer: self.tokenizer, eos: self.eos }
    }
}

/// Memory admission: refuse before the first byte of work when the host is under pressure (the front end
/// answers 503 `memory_pressure` with Retry-After; the text is the contract: `<code>: retry_after=<s>: <why>`)
fn memory_refusal(
    memory: &MemoryServices,
    prompt_tokens: usize,
    request: &GenerationRequest,
    context_tokens: u32,
) -> Option<BackendError> {
    let governor = memory.governor()?;
    let shape = leleka_memory::RequestShape {
        prompt_tokens: prompt_tokens as u64,
        max_new_tokens: u64::from(request.max_output_tokens),
        max_context: u64::from(context_tokens),
    };
    match governor.admit(&shape) {
        leleka_memory::Admission::Refuse(refusal) => Some(BackendError {
            code: ErrorCode::ResourceExhausted,
            message: format!("{}: retry_after={}: {}", refusal.code, refusal.retry_after_secs, refusal.message),
            retryable: refusal.status == 503,
        }),
        _ => None,
    }
}

/// The refusals that answer a generate command before any work: handle, readiness, prompt, context, memory.
fn admit_generate(
    env: &GenerateEnv<'_>,
    candidate: &LoadedModel,
    request: &GenerationRequest,
) -> Result<Vec<u32>, BackendError> {
    if candidate != env.loaded {
        return Err(invalid("unknown loaded model handle"));
    }
    if !env.shared.ready.load(Ordering::Acquire) {
        return Err(unavailable("native model is not ready"));
    }
    let prompt = prepare_prompt(env.tokenizer, request, env.context_tokens)?;
    if !context_fits(prompt.len(), request.max_output_tokens as usize, env.context_tokens) {
        return Err(exhausted("prompt and output exceed configured context"));
    }
    match memory_refusal(env.memory, prompt.len(), request, env.context_tokens) {
        Some(refusal) => Err(refusal),
        None => Ok(prompt),
    }
}

/// `Command::Generate`: admit, open the stream, run the request over the stack and send the terminal event.
pub(super) fn serve_generate(
    env: &GenerateEnv<'_>,
    stack: &mut Option<Stack<'_, '_>>,
    command: (LoadedModel, GenerationRequest, Arc<AtomicBool>, Reply<GenerationStream>),
) -> Result<(), BackendError> {
    let (candidate, request, cancel, reply) = command;
    let guard = ActiveGuard(env.shared);
    let prompt = match admit_generate(env, &candidate, &request) {
        Ok(prompt) => prompt,
        Err(error) => {
            let _ = reply.send(Err(error));
            return Ok(());
        }
    };
    let (sink, stream) =
        GenerationSink::bounded_channel(QUEUE).map_err(|_| unavailable("generation queue unavailable"))?;
    if reply.send(Ok(stream)).is_err() {
        return Ok(());
    }
    let Some(owner) = stack.as_mut() else {
        let _ = emit_terminal(&sink, stack_unavailable(), env.clock);
        return Ok(());
    };
    run_generation(env, owner, (&sink, &cancel), &prompt, &request);
    guard.release_then(&mut AfterResponse { owner, shared: env.shared });
    Ok(())
}

/// The owner after a request's terminal event: the end-of-decode prefix checkpoint it deferred
/// (`LELEKA_PREFIX_PARK_ASYNC`), then the prefix summary with the new node in it.
struct AfterResponse<'a, 'b, 'c> {
    owner: &'a mut Stack<'b, 'c>,
    shared: &'a Shared,
}
impl DeferredTail for AfterResponse<'_, '_, '_> {
    fn run_deferred_tail(&mut self) {
        if self.owner.prefix_after_response() {
            publish_prefix_summary(self.owner, self.shared);
        }
    }
}

fn stack_unavailable() -> GenerationTerminal {
    GenerationTerminal::Failed {
        code: ErrorCode::BackendUnavailable,
        message: "Original serve stack is not available".into(),
        retryable: false,
    }
}

/// One admitted request: the generation, its terminal event, the prefix summary and the stack's health afterwards.
fn run_generation(
    env: &GenerateEnv<'_>,
    owner: &mut Stack<'_, '_>,
    channel: (&GenerationSink, &AtomicBool),
    prompt: &[u32],
    request: &GenerationRequest,
) {
    let (sink, cancel) = channel;
    let (shared, clock) = (env.shared, env.clock);
    let to_serve = env.to_serve(request, prompt);
    let result = generate(owner, &env.client_link(sink, cancel), &env.vocabulary(), to_serve);
    let terminal = match result {
        Ok((reason, usage)) => GenerationTerminal::Completed { reason, usage },
        Err(GenerationFailure::Cancelled) => GenerationTerminal::Cancelled,
        Err(GenerationFailure::Backend(error)) => {
            GenerationTerminal::Failed { code: error.code, message: error.message, retryable: false }
        }
    };
    let _ = emit_terminal(sink, terminal, clock);
    publish_prefix_summary(owner, shared);
    if let Some(lost) = owner.health() {
        // a lost physical owner cannot be repaired in place: stop serving, keep the process
        // alive for an orderly unload
        use std::io::Write;
        let _ = writeln!(std::io::stderr().lock(), "leleka-serve stack health: class={lost:?}");
        shared.ready.store(false, Ordering::Release);
    }
}

/// Close the stack (if there still is one).
pub(super) fn close_stack(stack: Option<Stack<'_, '_>>) -> Result<(), BackendError> {
    match stack {
        Some(stack) => stack.close().map_err(|_| unavailable("Original serve stack cleanup failed")),
        None => Ok(()),
    }
}

/// Close the context once the stack's borrow of it has ended. The outer error is a context still borrowed.
pub(super) fn close_context(context: Rc<Context<'_>>) -> Result<Result<(), BackendError>, BackendError> {
    Ok(Rc::try_unwrap(context)
        .map_err(|_| unavailable("native context still borrowed"))?
        .close()
        .map_err(|_| unavailable("native context cleanup failed")))
}

/// The report of a stack that opened: the cache line, the prefix summary, the page cache given back and the settings
/// and context ceiling the telemetry carries.
pub(super) fn publish_open(
    stack: &Stack<'_, '_>,
    shared: &Shared,
    state: (&OriginalServeOptions, &[PathBuf]),
    sizes: (u32, i32),
    memory: &MemoryServices,
) {
    let (options, model_files) = state;
    let (context_tokens, workers) = sizes;
    emit_cache_line(stack);
    publish_prefix_summary(stack, shared);
    crate::load_clock::lap("serve_stack_open_total");
    #[cfg(target_os = "linux")]
    drop_model_page_cache(memory, options, model_files);
    #[cfg(not(target_os = "linux"))]
    let _ = (model_files, memory);
    leleka_memory::telemetry::set_settings(crate::serve_tuning::describe(options, context_tokens, workers, None));
    // operator telemetry: GPU/RAM/CPU once a second, throughput and cache hits recorded per request
    leleka_memory::telemetry::set_context_max(u64::from(context_tokens));
}
