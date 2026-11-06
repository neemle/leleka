//! Steps of the Original owner loop `run`, moved out of it by STRA-338 (size): each helper does one step of the loop in the
//! order `run` did it; early exits of `run` stay in `run`.

#[allow(unused_imports)]
use super::*;
use leleka_backend_api::GenerationStream;
use leleka_cuda_driver::Context;
use std::sync::Arc;
use std::time::Instant;

type Stack<'a, 'ctx> = OriginalServeStack<'a, 'ctx>;

/// Open the stack over the binding, with the start-up report before it. Returns the stack and its worker count.
pub(super) fn open_run_stack<'a, 'ctx>(
    binding: &'a ModelBinding,
    context: &'ctx Rc<Context<'ctx>>,
    options: &OriginalServeOptions,
    context_tokens: u32,
    loaded: &LoadedModel,
    model_files: &[PathBuf],
) -> Result<(Stack<'a, 'ctx>, i32), BackendError> {
    let config = stack_config(options, context_tokens)?;
    let workers = config.cpu_workers;
    // STRA-325: build id, recorded model digest and effective tuning, once, before the stack opens (operator log only; reads nothing the stack uses)
    crate::serve_meta::emit(&crate::serve_meta::startup_lines(
        &crate::serve_meta::BuildInfo::current(),
        &crate::serve_meta::ProfileInfo::from_settings(crate::settings::process()),
        &crate::serve_meta::ModelInfo::recorded(&loaded.descriptor.artifact_digest, model_files),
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

/// The first release (right after the expert bank was copied) cannot see what the stack open reads next: the dense tensors of shard 0 and the
/// MTP pack go through the page cache (4-5 GiB measured at idle on the 5090), and the resident copies are in the engine's own memory. Give
/// those pages back too, so that no model byte is held twice (clean pages only, POSIX_FADV_DONTNEED, never drop_caches; best effort).
#[cfg(target_os = "linux")]
pub(super) fn drop_model_page_cache(options: &OriginalServeOptions, model_files: &[PathBuf]) {
    if options.expert_source == crate::backend::ExpertSource::Resident {
        let mut files: Vec<PathBuf> = model_files.to_vec();
        if let Some(dir) = options.mtp_rt_directory.as_ref() {
            files.extend(["experts.bin", "dense.bin"].map(|name| dir.join(name)));
        }
        let paths: Vec<&std::path::Path> = files.iter().map(PathBuf::as_path).collect();
        crate::memory_governor::drop_file_cache(&paths);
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

/// The run-time state of the owner loop that `Command::Reconfigure` may replace.
pub(super) struct Live<'r, 'a, 'ctx> {
    pub(super) options: &'r mut OriginalServeOptions,
    pub(super) context_tokens: &'r mut u32,
    pub(super) workers: &'r mut i32,
    pub(super) stack: &'r mut Option<Stack<'a, 'ctx>>,
}

/// What a reconfigure reads: the owners the new stack is built over, the shared flags and the clock.
pub(super) struct ReopenEnv<'a, 'ctx, 'r> {
    pub(super) binding: &'a ModelBinding,
    pub(super) context: &'ctx Rc<Context<'ctx>>,
    pub(super) shared: &'r Shared,
    pub(super) clock: &'r SystemClock,
}

/// The old stack is closed before the new one opens, so the new one's pinned host memory (K/V, rings, pools) must fit in
/// what is free now. Refuse up front on a starved host instead of leaving the engine without a stack (live native run 2026-10-25).
fn refuse_starved_host() -> Result<(), BackendError> {
    if let Some(governor) = leleka_memory::Governor::global() {
        let need = governor.policy().soft_floor.saturating_add(RECONFIGURE_HEADROOM_BYTES);
        if let Some(available) = governor.probe().effective_available().filter(|available| *available < need) {
            return Err(BackendError {
                code: ErrorCode::ResourceExhausted,
                message: format!(
                    "reconfigure refused: only {} MiB of host memory are available and reopening the serve stack needs {} MiB (the soft floor plus {} MiB); free memory first or restart with `leleka up`; nothing was changed",
                    available >> 20,
                    need >> 20,
                    RECONFIGURE_HEADROOM_BYTES >> 20
                ),
                retryable: false,
            });
        }
    }
    Ok(())
}

fn open_stack<'a, 'ctx>(
    env: &ReopenEnv<'a, 'ctx, '_>,
    options: &OriginalServeOptions,
    tokens: u32,
) -> Result<(Stack<'a, 'ctx>, i32), BackendError> {
    let config = stack_config(options, tokens)?;
    let workers = config.cpu_workers;
    let opened = OriginalServeStack::open(env.binding, env.context.as_ref(), Rc::clone(env.context), config)
        .map_err(|failure| open_error(&failure))?;
    Ok((opened, workers))
}

/// The previous settings are reopened after the new ones failed; with no stack left the process ends a moment after the reply.
fn roll_back<'a, 'ctx>(
    env: &ReopenEnv<'a, 'ctx, '_>,
    live: &mut Live<'_, 'a, 'ctx>,
    failure: &BackendError,
) -> Result<(), BackendError> {
    use std::io::Write;
    let _ = writeln!(
        std::io::stderr().lock(),
        "leleka-serve reconfigure failed: {}; reopening with the previous settings",
        failure.message
    );
    match open_stack(env, live.options, *live.context_tokens) {
        Ok((again, w)) => {
            publish_prefix_summary(&again, env.shared);
            *live.stack = Some(again);
            *live.workers = w;
            env.shared.ready.store(true, Ordering::Release);
        }
        Err(_) => {
            env.shared.shutdown.store(true, Ordering::Release);
            return Err(exit_for_restart());
        }
    }
    Ok(())
}

/// No stack is left and none can be built here: end the process a moment after the reply goes out so that the
/// supervisor starts a fresh engine instead of keeping a half-dead one.
fn exit_for_restart() -> BackendError {
    use std::io::Write;
    let _ = writeln!(
        std::io::stderr().lock(),
        "leleka-serve: reconfigure and rollback both failed; exiting so that the supervisor restarts the engine"
    );
    thread::spawn(|| {
        thread::sleep(Duration::from_secs(2));
        std::process::exit(70);
    });
    unavailable("reconfigure failed and the previous settings could not be restored")
}

/// Close the old stack and open one with the new settings; on failure the previous settings come back and the reply is the refusal.
fn swap_stack<'a, 'ctx>(
    env: &ReopenEnv<'a, 'ctx, '_>,
    live: &mut Live<'_, 'a, 'ctx>,
    next: (OriginalServeOptions, u32),
) -> Result<(), BackendError> {
    let (next_options, next_context) = next;
    match open_stack(env, &next_options, next_context) {
        Ok((opened, w)) => {
            publish_prefix_summary(&opened, env.shared);
            *live.stack = Some(opened);
            *live.options = next_options;
            *live.context_tokens = next_context;
            *live.workers = w;
            Ok(())
        }
        Err(failure) => {
            roll_back(env, live, &failure)?;
            Err(BackendError {
                code: ErrorCode::InvalidRequest,
                message: format!("reconfigure refused: {}; the previous settings are back", failure.message),
                retryable: false,
            })
        }
    }
}

/// `Command::Reconfigure`: new inference settings as a JSON document; the reply is the effective settings.
pub(super) fn reconfigure<'a, 'ctx>(
    env: &ReopenEnv<'a, 'ctx, '_>,
    live: &mut Live<'_, 'a, 'ctx>,
    text: &str,
) -> Result<String, BackendError> {
    let tuning = crate::serve_tuning::Tuning::parse(text).map_err(super::super::super::invalid_dynamic)?;
    let mut next_options = live.options.clone();
    let mut next_context = *live.context_tokens;
    let changed = tuning.apply(&mut next_options, &mut next_context).map_err(super::super::super::invalid_dynamic)?;
    if changed.is_empty() || live.stack.is_none() {
        return Ok(crate::serve_tuning::describe(live.options, *live.context_tokens, *live.workers, None).to_string());
    }
    use std::io::Write;
    refuse_starved_host()?;
    let _ = writeln!(std::io::stderr().lock(), "leleka-serve reconfigure: {changed:?}; reopening the serve stack");
    let started = env.clock.now();
    env.shared.ready.store(false, Ordering::Release);
    if let Some(old) = live.stack.take() {
        if old.close().is_err() {
            env.shared.shutdown.store(true, Ordering::Release);
            return Err(unavailable("Original serve stack cleanup failed during reconfigure"));
        }
    }
    swap_stack(env, live, (next_options, next_context))?;
    Ok(publish_effective(env, live, started))
}

/// The new stack serves: ready again, the telemetry carries the effective settings, which are also the reply.
fn publish_effective(env: &ReopenEnv<'_, '_, '_>, live: &Live<'_, '_, '_>, started: Instant) -> String {
    use std::io::Write;
    env.shared.ready.store(true, Ordering::Release);
    leleka_memory::telemetry::set_context_max(u64::from(*live.context_tokens));
    let effective = crate::serve_tuning::describe(live.options, *live.context_tokens, *live.workers, None);
    leleka_memory::telemetry::set_settings(effective.clone());
    let _ = writeln!(
        std::io::stderr().lock(),
        "leleka-serve reconfigure done in {:.1} s",
        env.clock.since(started).as_secs_f64()
    );
    effective.to_string()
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
}

/// Memory admission: refuse before the first byte of work when the host is under pressure (the front end
/// answers 503 `memory_pressure` with Retry-After; the text is the contract: `<code>: retry_after=<s>: <why>`)
fn memory_refusal(prompt_tokens: usize, request: &GenerationRequest, context_tokens: u32) -> Option<BackendError> {
    let governor = leleka_memory::Governor::global()?;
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
    match memory_refusal(prompt.len(), request, env.context_tokens) {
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
    let _guard = ActiveGuard(env.shared);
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
    Ok(())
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
    let result = generate(owner, env.tokenizer, sink, cancel, shared, env.eos, prompt, request, env.spec_min_p, clock);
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
