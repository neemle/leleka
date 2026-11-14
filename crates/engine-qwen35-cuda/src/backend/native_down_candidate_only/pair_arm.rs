//! One actual owner generation on a fresh target/draft state: bounded stream consumer, failure artifact and the
//! measurement record of a completed arm.
use super::{
    AtomicBool, CacheCounts, Duration, EvaluationExecution, EvaluationMeasurement, FRAME_LIMIT, FinishReason,
    Generation, GenerationEvent, GenerationFailure, GenerationRequest, GenerationSink, GenerationStream,
    GenerationTerminal, ModelBinding, MtpContinuation, Ordering, QUEUE, Rc, Shared, SystemClock, Tokenizer, Usage,
    Value, WindowWitness, cache, cache_json, emit_terminal, generate_mtp_resume, json, measurement, path, save, thread,
};
#[cfg(feature = "preview-path")]
use super::{DenseWeightCache, Instant, KarPleCache, MoeWeightCache, OutputStage, QwenSession};

const WALL_BOUNDARY: &str = "immediately before generate_mtp_resume through terminal, actual channel EOF and \
    consumer join; excludes session teardown and helpers";

pub(super) struct Arm {
    pub(super) measurement: EvaluationMeasurement,
    pub(super) text: String,
    pub(super) usage: Usage,
    pub(super) reason: FinishReason,
    pub(super) request_wall: Duration,
    pub(super) first_text: Option<Duration>,
}
fn window_json(w: &WindowWitness) -> Value {
    json!({"draft_steps":w.draft_steps,"verified_ids":w.verified_ids,"verified_count":w.verified_count,
        "authoritative_eos":w.authoritative_eos,"accepted_non_eos_drafts":w.accepted_non_eos_drafts})
}
fn usage_json(u: &Usage) -> Value {
    json!({"input_tokens":u.input_tokens,"output_tokens":u.output_tokens,"reused_input_tokens":u.reused_input_tokens})
}
fn ns(duration: Duration) -> u64 {
    u64::try_from(duration.as_nanos()).unwrap()
}
impl Arm {
    pub(super) fn json(&self, phase: &str, policy: &str) -> Value {
        let m = &self.measurement;
        let windows: Vec<_> = m.windows.iter().map(window_json).collect();
        json!({"phase":phase,"execution_policy":policy,"input_token_ids":m.input_token_ids,
            "output_token_ids":m.output_token_ids,"retained_prefix_tokens":m.retained_prefix_tokens,
            "prefill_ns":ns(m.prefill),"decode_ns":ns(m.decode),"request_wall_ns":ns(self.request_wall),
            "first_text_ns":self.first_text.map(ns),
            "wall_boundary":WALL_BOUNDARY,
            "windows":windows,"cache_before":cache_json(m.cache_before),"cache_after":cache_json(m.cache_after),
            "completed":m.completed,"stopped":m.stopped,"terminal_published":m.terminal_published,
            "text":self.text,"usage":usage_json(&self.usage),"finish_reason":format!("{:?}",self.reason)})
    }
    pub(super) fn offered(&self) -> usize {
        self.measurement.windows.iter().map(|w| w.draft_steps).sum()
    }
}
pub(super) struct Inputs<'a, 'ctx, 'driver> {
    pub(super) binding: &'a ModelBinding,
    pub(super) output: &'a OutputStage<'ctx, 'driver>,
    pub(super) kar: &'a mut KarPleCache<'ctx>,
    pub(super) moe: &'a mut MoeWeightCache<'ctx>,
    pub(super) dense: &'a DenseWeightCache<'ctx>,
    pub(super) tokenizer: &'a Tokenizer,
    pub(super) context: &'a Rc<leleka_cuda_driver::Context<'ctx>>,
    pub(super) eos: u32,
    pub(super) shared: Shared,
}
type Drained = (String, Option<Usage>, Option<GenerationTerminal>, Option<Instant>);
fn drain_stream(mut stream: GenerationStream) -> Drained {
    let mut text = String::new();
    let mut usage = None;
    let mut terminal = None;
    let mut first_text_at = None;
    while let Some(event) = stream.recv().expect("pair stream missing terminal") {
        match event {
            GenerationEvent::TextDelta { text: delta } => {
                if !delta.is_empty() && first_text_at.is_none() {
                    first_text_at = Some(Instant::now());
                }
                assert!(text.len() + delta.len() <= FRAME_LIMIT);
                text.push_str(&delta);
            }
            GenerationEvent::Usage(value) => {
                assert!(usage.replace(value).is_none());
            }
            GenerationEvent::Terminal(value) => {
                assert!(terminal.replace(value).is_none());
            }
            GenerationEvent::ToolCallDelta { .. } => {
                panic!("text-only public pair emitted unexpected typed tool")
            }
        }
    }
    (text, usage, terminal, first_text_at)
}
/// The channel, its consumer thread, the measurement recorder and the request clock of one arm.
struct Running {
    sink: GenerationSink,
    drain: thread::JoinHandle<Drained>,
    recorder: std::cell::RefCell<measurement::Recorder>,
    cancel: AtomicBool,
    started: Instant,
}
impl Running {
    fn open(ids: &[u32], max_output_tokens: u32) -> Self {
        let cancel = AtomicBool::new(false);
        let (sink, stream) = GenerationSink::bounded_channel(QUEUE).expect("actual pair channel refused");
        let drain = thread::spawn(move || drain_stream(stream));
        let recorder = std::cell::RefCell::new(measurement::Recorder::new(ids, max_output_tokens));
        Running { sink, drain, recorder, cancel, started: Instant::now() }
    }
}
/// What the failure artifact records besides the progress of the recorder.
struct FailureFacts<'a> {
    terminal: &'a GenerationTerminal,
    published: bool,
    consumer_failed: bool,
    drained: &'a Drained,
    request_wall: Duration,
    started: Instant,
    /// Allocated bytes, budget bytes and whether this was the Native control arm.
    device: (usize, usize, bool),
}
fn failure_json(facts: &FailureFacts<'_>, progress: (&[u32], usize, bool), phase: &str) -> Value {
    let (text, seen_usage, seen_terminal, first_text_at) = facts.drained;
    json!({"terminal":format!("{:?}", facts.terminal),"terminal_published":facts.published,
        "terminal_seen_matches":seen_terminal.as_ref()==Some(facts.terminal),
        "consumer_failed":facts.consumer_failed,"usage_seen":seen_usage.as_ref().map(usage_json),
        "public_text":text,"text_bytes":text.len(),"actual_observed_output_ids":progress.0,
        "window_count":progress.1,"prefill_completed":progress.2,"phase":phase,
        "request_wall_ns":ns(facts.request_wall),
        "first_text_ns":first_text_at.map(|at|ns(at.duration_since(facts.started))),
        "allocated_at_failure":facts.device.0,"device_budget_bytes":facts.device.1,
        "is_native_control":facts.device.2})
}
fn terminal_of(failure: GenerationFailure) -> GenerationTerminal {
    match failure {
        GenerationFailure::Cancelled => GenerationTerminal::Cancelled,
        GenerationFailure::Backend(error) => {
            GenerationTerminal::Failed { code: error.code, message: error.message, retryable: false }
        }
    }
}
impl<'ctx, 'driver> Inputs<'_, 'ctx, 'driver> {
    fn announce(&self, phase: &str, execution: EvaluationExecution) {
        eprintln!(
            "PUBLIC arm-start phase={phase} is_native_control={} allocated={} budget={}",
            execution == EvaluationExecution::Native,
            self.context.allocated_bytes(),
            self.context.budget_bytes()
        );
    }
    /// Publishes the terminal, joins the consumer and keeps a bounded artifact; never returns.
    fn fail(&self, run: Running, failure: GenerationFailure, phase: &str, execution: EvaluationExecution) -> ! {
        let terminal = terminal_of(failure);
        let diagnostic = format!("{terminal:?}");
        let published = emit_terminal(&run.sink, terminal.clone(), &SystemClock).is_ok();
        drop(run.sink);
        let joined = run.drain.join();
        let consumer_failed = joined.is_err();
        let drained = joined.unwrap_or_default();
        let request_wall = run.started.elapsed();
        let progress = run.recorder.borrow();
        let device =
            (self.context.allocated_bytes(), self.context.budget_bytes(), execution == EvaluationExecution::Native);
        let facts = FailureFacts {
            terminal: &terminal,
            published,
            consumer_failed,
            drained: &drained,
            request_wall,
            started: run.started,
            device,
        };
        let artifact = failure_json(&facts, progress.diagnostic_progress(), phase);
        save(&path("LELEKA_STRA169_PAIR_OUTPUT"), "GENERATION-FAILURE.json", &artifact);
        eprintln!("PUBLIC generation terminal={diagnostic}");
        panic!("actual public pair generation failed; bounded failure artifact retained");
    }
    fn generation<'a>(
        &'a mut self,
        run: &'a Running,
        session: &'a mut QwenSession<'ctx>,
        execution: EvaluationExecution,
    ) -> Generation<'a, 'ctx, 'driver, SystemClock> {
        Generation {
            measurement: Some(&run.recorder),
            execution,
            binding: self.binding,
            output: self.output,
            kar_cache: Some(&mut *self.kar),
            moe_cache: &mut *self.moe,
            dense_cache: self.dense,
            session,
            tokenizer: self.tokenizer,
            sink: &run.sink,
            cancel: &run.cancel,
            shared: &self.shared,
            context_tokens: 262144,
            eos: self.eos,
            mtp: true,
            clock: SystemClock,
        }
    }
    pub(super) fn arm(
        &mut self,
        req: &GenerationRequest,
        ids: &[u32],
        execution: EvaluationExecution,
        phase: &'static str,
    ) -> Arm {
        self.announce(phase, execution);
        // Fresh genuine target state and fresh actual decoder. No position reset,
        // invented prefix, checkpoint reuse or cached-token count substitution.
        let mut session = QwenSession::for_binding_on_shared_device(self.binding, Rc::clone(self.context));
        let before = cache(self.moe.counters(), self.dense.counters());
        let run = Running::open(ids, req.max_output_tokens);
        let mut pending = None;
        let generation = self.generation(&run, &mut session, execution);
        let result = generate_mtp_resume(generation, ids, req.max_output_tokens, None, &mut pending);
        let (reason, usage) = match result {
            Ok(value) => value,
            Err(failure) => self.fail(run, failure, phase, execution),
        };
        let arm = self.finish(run, (reason, usage), (pending, session), before);
        assert_eq!(arm.measurement.input_token_ids, ids);
        assert_eq!(arm.measurement.retained_prefix_tokens, 0);
        arm
    }
    fn assert_ready(&self, cancel: &AtomicBool) {
        assert!(!cancel.load(Ordering::Acquire));
        assert!(self.shared.ready.load(Ordering::Acquire));
        assert!(!self.shared.shutdown.load(Ordering::Acquire));
    }
    fn measure(
        &self,
        recorder: std::cell::RefCell<measurement::Recorder>,
        before: CacheCounts,
        (reason, usage): (&FinishReason, &Usage),
        published: bool,
    ) -> EvaluationMeasurement {
        let stopped = matches!(reason, FinishReason::Stop);
        let usage_ids = Some((usage.input_tokens, usage.output_tokens, usage.reused_input_tokens));
        let after = cache(self.moe.counters(), self.dense.counters());
        recorder
            .into_inner()
            .finish(
                measurement::CacheSpan { before, after },
                measurement::RequestEnding {
                    is_completed: true,
                    is_stopped: stopped,
                    is_terminal_published: published,
                },
                usage_ids,
            )
            .expect("actual owner measurement refused")
    }
    fn finish(
        &self,
        run: Running,
        (reason, usage): (FinishReason, Usage),
        (pending, session): (Option<MtpContinuation>, QwenSession<'ctx>),
        before: CacheCounts,
    ) -> Arm {
        let terminal = GenerationTerminal::Completed { reason: reason.clone(), usage: usage.clone() };
        let published = emit_terminal(&run.sink, terminal.clone(), &SystemClock).is_ok();
        drop(run.sink);
        let (text, seen_usage, seen_terminal, first_text_at) = run.drain.join().expect("actual pair consumer failed");
        let request_wall = run.started.elapsed();
        let first_text = first_text_at.map(|at| at.duration_since(run.started));
        assert!(published && seen_terminal.as_ref() == Some(&terminal));
        assert!(seen_usage.as_ref() == Some(&usage));
        self.assert_ready(&run.cancel);
        drop(pending);
        drop(session);
        let measured = self.measure(run.recorder, before, (&reason, &usage), published);
        Arm { measurement: measured, text, usage, reason, request_wall, first_text }
    }
}
