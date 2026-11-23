//! One Generate command of the serve loop: admit it, resume or start a session, generate, publish the terminal.
#[cfg(feature = "preview-path")]
use super::QwenSession;
use super::{
    ActiveGuard, Arc, AtomicBool, BackendError, Conversations, Counters, GenerationRequest, GenerationSink,
    GenerationStream, LoadedModel, ModelBinding, MtpContinuation, Ordering, Outcome, PrefixSession, QUEUE, Rc, Reply,
    Serving, Shared, TerminalGates, append_compatible, deliver_measurement, emit_terminal, invalid,
    log_conversation_events, log_generation_cache, measurement, prepare_prompt, run_generation, terminal_admit,
    terminal_of, unavailable, verdict,
};
use std::cell::RefCell;

/// One Generate command as it arrived.
pub(super) struct Job {
    pub(super) candidate: LoadedModel,
    pub(super) request: GenerationRequest,
    pub(super) cancel: Arc<AtomicBool>,
    pub(super) reply: Reply<GenerationStream>,
}

impl Job {
    pub(super) fn new(
        candidate: LoadedModel,
        request: GenerationRequest,
        cancel: Arc<AtomicBool>,
        reply: Reply<GenerationStream>,
    ) -> Self {
        Self { candidate, request, cancel, reply }
    }
}

/// An admitted job: its prompt tokens and the sink its stream is published on.
pub(super) struct Admitted {
    pub(super) prompt: Vec<u32>,
    pub(super) sink: GenerationSink,
}

/// What one exchange works on. Fields are in the order they are dropped.
pub(super) struct Exchange<'c> {
    pub(super) measured: Option<RefCell<measurement::Recorder>>,
    pub(super) resume: Option<MtpContinuation>,
    pub(super) session: QwenSession<'c>,
    pub(super) pending_prefix: Option<MtpContinuation>,
    pub(super) before: Counters,
}
impl<'c> Exchange<'c> {
    pub(super) fn begin(
        sv: &Serving<'_, 'c, '_>,
        session: QwenSession<'c>,
        resume: Option<MtpContinuation>,
        admitted: &Admitted,
        job: &Job,
    ) -> Self {
        let before = Counters::of(sv.weights);
        let measured = sv.env.observer.map(|_| {
            RefCell::new(measurement::Recorder::with_clock(
                &admitted.prompt,
                job.request.max_output_tokens,
                sv.env.clock,
            ))
        });
        Self { measured, resume, session, pending_prefix: None, before }
    }
}

pub(super) fn handle_generate<'c>(
    sv: &mut Serving<'_, 'c, '_>,
    conversations: &mut Conversations<'c>,
    job: Job,
) -> Result<(), BackendError> {
    let _guard = ActiveGuard(sv.env.shared);
    let Some(admitted) = admit(sv, conversations, &job)? else {
        return Ok(());
    };
    let (session, resume) = start_session(sv, conversations, &admitted.prompt);
    let mut exchange = Exchange::begin(sv, session, resume, &admitted, &job);
    let outcome = run_generation(sv, &job, &admitted, &mut exchange);
    log_generation_cache(sv, exchange.before, &outcome);
    if let Some(continuation) = conclude(sv, &job, &admitted, &mut exchange, outcome) {
        publish_prefix(sv, conversations, continuation, exchange.session);
    }
    log_conversation_events(conversations);
    Ok(())
}

/// Refusals clear the resident conversations and answer the caller; `None` ends the exchange.
fn admit<'c>(
    sv: &Serving<'_, 'c, '_>,
    conversations: &mut Conversations<'c>,
    job: &Job,
) -> Result<Option<Admitted>, BackendError> {
    let prompt = match prompt_for(sv, job) {
        Ok(prompt) => prompt,
        Err(error) => {
            conversations.clear();
            let _ = job.reply.send(Err(error));
            return Ok(None);
        }
    };
    let (sink, stream) =
        GenerationSink::bounded_channel(QUEUE).map_err(|_| unavailable("generation queue unavailable"))?;
    if job.reply.send(Ok(stream)).is_err() {
        conversations.clear();
        return Ok(None);
    }
    Ok(Some(Admitted { prompt, sink }))
}

/// The prompt tokens of an acceptable job, or the refusal to answer it with.
fn prompt_for(sv: &Serving<'_, '_, '_>, job: &Job) -> Result<Vec<u32>, BackendError> {
    if job.candidate != *sv.loaded {
        return Err(invalid("unknown loaded model handle"));
    }
    if !sv.env.shared.ready.load(Ordering::Acquire) {
        return Err(unavailable("native model is not ready"));
    }
    prepare_prompt(&sv.bound.tokenizer, &job.request, sv.env.config.context_tokens)
}

fn start_session<'c>(
    sv: &Serving<'_, 'c, '_>,
    conversations: &mut Conversations<'c>,
    prompt: &[u32],
) -> (QwenSession<'c>, Option<MtpContinuation>) {
    match take_resumable(sv, conversations, prompt) {
        Some(entry) => (entry.session, Some(entry.continuation)),
        None => {
            let fresh = QwenSession::for_binding_on_shared_device(&sv.bound.binding, Rc::clone(sv.context));
            (fresh, None)
        }
    }
}

// Take before attempting any work: no failed/cancelled request
// may leave the entry it consumed behind. A candidate must be
// for this handle, a strict token-prefix of the prompt, and
// still validate against the device; a live session that is
// not the one continuing is parked (when enabled), not lost.
fn take_resumable<'c>(
    sv: &Serving<'_, 'c, '_>,
    conversations: &mut Conversations<'c>,
    prompt: &[u32],
) -> Option<PrefixSession<'c>> {
    let (loaded, binding, shared) = (sv.loaded, &sv.bound.binding, sv.env.shared);
    conversations
        .take_for(prompt, |entry| resumable(entry, loaded, binding, shared, prompt))
        .map(|resumed| resumed.session)
}

fn resumable(
    entry: &PrefixSession<'_>,
    loaded: &LoadedModel,
    binding: &ModelBinding,
    shared: &Shared,
    prompt: &[u32],
) -> bool {
    if entry.loaded != *loaded
        || !append_compatible(binding.input_constants().bound_cells(), &entry.continuation.tokens, prompt)
    {
        return false;
    }
    let resume = &entry.continuation;
    match resume.decoder.validate_resume(binding, &entry.session, &resume.product, &resume.tokens) {
        Ok(()) => true,
        Err(crate::qwen_forward::contract::Error::CudaExecution) => {
            // Dropping a poisoned session cannot mint a fresh
            // healthy session on the same actor/context.
            shared.ready.store(false, Ordering::Release);
            false
        }
        Err(_) => false,
    }
}

/// Publish the terminal, deliver the measurement, and return the continuation that may be resumed later.
fn conclude(
    sv: &Serving<'_, '_, '_>,
    job: &Job,
    admitted: &Admitted,
    x: &mut Exchange<'_>,
    outcome: Outcome,
) -> Option<MtpContinuation> {
    let verdict = verdict(&outcome);
    let shared = sv.env.shared;
    // Terminal publication is bounded too; after transport loss,
    // closing without a terminal is reported as MissingTerminal.
    let published = emit_terminal(&admitted.sink, terminal_of(outcome), &sv.env.clock).is_ok();
    let candidate = x.pending_prefix.take();
    let gates = TerminalGates {
        is_completed: verdict.stopped,
        is_published: published,
        is_cancelled: job.cancel.load(Ordering::Acquire),
        is_shutdown: shared.shutdown.load(Ordering::Acquire),
        is_closed: admitted.sink.is_closed(),
        is_ready: shared.ready.load(Ordering::Acquire),
    };
    let continuation = terminal_admit(candidate, gates);
    deliver_measurement(sv, x, &verdict, published);
    continuation
}

fn publish_prefix<'c>(
    sv: &Serving<'_, 'c, '_>,
    conversations: &mut Conversations<'c>,
    continuation: MtpContinuation,
    session: QwenSession<'c>,
) {
    let committed = continuation.tokens.clone();
    let loaded = sv.loaded.clone();
    conversations.publish(&committed, PrefixSession { loaded, session, continuation });
}
