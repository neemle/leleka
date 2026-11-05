//! The request lifecycle of the Original serve path on a scripted device (STRA-338 S15).
//!
//! `generate` (events, usage, deadline, cancel), `run_request` (admission, resume, reset, finish), `PromptPlan`, the
//! prefix cache, the engine, the controller and the serve loop are the production code; only the device is a
//! `FakeDevice` (no GPU). Time is a `ManualClock` that the device moves by the scripted cost of a chunk or a round, so
//! the deadline and the prefill/decode accounting are exact. Normal completion, stop, length, acceptance and timing
//! are here; `ends` holds the cancel, deadline and error exits, `prefix` the cross-session cache.
use super::*;
use crate::qwen_forward::original_serve_engine::{ServeOutcome, ServeStop};
use crate::qwen_forward::original_serve_request::{ServeDevice, ServeError, ServeRequest};
use crate::qwen_forward::original_serve_stack::lifecycle_fake::{
    FakeDevice, FakeStack, Script, greedy_continuation,
};
use leleka_obs::time::ManualClock;

mod ends;
mod prefix;

/// An id the model never produces: no request stops on it.
const NO_EOS: i32 = 200;
const HOUR_MS: u64 = 3_600_000;

fn prompt_of(n: usize, seed: usize) -> Vec<i32> {
    (0..n)
        .map(|i| 33 + ((i * 13 + 5 + 40 * seed) % 90) as i32)
        .collect()
}

fn prompt(n: usize) -> Vec<i32> {
    prompt_of(n, 0)
}

/// The text the model must produce for the first `count` tokens after `prompt`, whatever the acceptance pattern.
fn expect(prompt: &[i32], count: usize) -> String {
    let tokens = greedy_continuation(*prompt.last().unwrap(), count);
    tokens.iter().map(|&t| t as u8 as char).collect()
}

#[derive(Debug, PartialEq)]
enum Ended {
    Done(FinishReason, Usage),
    Cancelled,
    Failed(ErrorCode, String),
}

struct Run {
    ended: Ended,
    text: String,
    usage_events: Vec<Usage>,
}

fn ended(result: Result<(FinishReason, Usage), GenerationFailure>) -> Ended {
    match result {
        Ok((reason, usage)) => Ended::Done(reason, usage),
        Err(GenerationFailure::Cancelled) => Ended::Cancelled,
        Err(GenerationFailure::Backend(e)) => Ended::Failed(e.code, e.message),
    }
}

fn drain(stream: &mut GenerationStream) -> (String, Vec<Usage>) {
    let (mut text, mut usage) = (String::new(), Vec::new());
    while let Ok(Some(event)) = stream.recv() {
        match event {
            GenerationEvent::TextDelta { text: delta } => text.push_str(&delta),
            GenerationEvent::Usage(u) => usage.push(u),
            _ => {}
        }
    }
    (text, usage)
}

fn tokenizer() -> Tokenizer {
    let (alphabet, _) = leleka_tokenizer::byte_alphabet();
    let tokens = alphabet.iter().map(char::to_string).collect();
    Tokenizer::from_vocabulary("gpt2", "qwen35", tokens, vec![], None).unwrap()
}

fn generation_request(max_new: u32) -> GenerationRequest {
    GenerationRequest {
        request_id: "lifecycle".into(),
        prompt: String::new(),
        max_output_tokens: max_new,
        temperature_milli: 0,
        sampling: Default::default(),
    }
}

struct Rig {
    dev: FakeDevice,
    stack: FakeStack,
    clock: ManualClock,
    tokenizer: Tokenizer,
    cancel: Arc<AtomicBool>,
    shared: Shared,
}

impl Rig {
    fn new(script: Script, prefix: bool) -> Self {
        let clock = ManualClock::new();
        let dev = FakeDevice::new(script, clock.clone());
        let cancel = Arc::new(AtomicBool::new(false));
        dev.watch_cancel(Arc::clone(&cancel));
        let stack = FakeStack::new(dev.clone(), clock.clone(), prefix);
        let shared = Shared {
            ready: AtomicBool::new(true),
            shutdown: AtomicBool::new(false),
            active: Mutex::new(None),
        };
        let tokenizer = tokenizer();
        Self {
            dev,
            stack,
            clock,
            tokenizer,
            cancel,
            shared,
        }
    }

    /// One request through the production `generate`, with the events the client would see.
    fn run(&mut self, prompt: &[i32], max_new: u32, eos: i32) -> Run {
        let (sink, mut stream) = GenerationSink::channel();
        let ids: Vec<u32> = prompt.iter().map(|&t| t as u32).collect();
        let result = self.generate(&sink, &ids, &generation_request(max_new), eos);
        let terminal = GenerationEvent::Terminal(GenerationTerminal::Cancelled);
        sink.try_emit(terminal).unwrap();
        let (text, usage_events) = drain(&mut stream);
        Run {
            ended: ended(result),
            text,
            usage_events,
        }
    }

    fn generate(
        &mut self,
        sink: &GenerationSink,
        ids: &[u32],
        request: &GenerationRequest,
        eos: i32,
    ) -> Result<(FinishReason, Usage), GenerationFailure> {
        let Self {
            stack,
            tokenizer,
            cancel,
            shared,
            clock,
            ..
        } = self;
        let generate = original_serve::runner::generate;
        generate(
            stack, tokenizer, sink, cancel, shared, eos as u32, ids, request, 0.0, &*clock,
        )
    }

    /// One request straight through `run_request`, for the outcome `generate` does not return.
    fn serve(&mut self, prompt: &[i32], max_new: usize) -> Result<ServeOutcome, ServeError> {
        let request = ServeRequest::new(prompt.to_vec(), max_new, None, 1, 0.0, vec![NO_EOS]);
        self.stack.serve(&request, &mut |_| Ok(()), &mut || false)
    }

    fn position_of(&self, line: &str) -> usize {
        let all = self.dev.lines("");
        all.iter()
            .position(|l| l == line)
            .unwrap_or_else(|| panic!("{line} missing in {all:?}"))
    }

    /// The device log lines that start with `prefix`, in order.
    fn log(&self, prefix: &str) -> Vec<String> {
        self.dev.lines(prefix)
    }

    fn last_line(&self) -> String {
        self.dev.lines("").pop().unwrap_or_default()
    }

    fn assert_in_order(&self, lines: &[&str]) {
        let at: Vec<usize> = lines.iter().map(|l| self.position_of(l)).collect();
        assert!(at.windows(2).all(|w| w[0] < w[1]), "{lines:?} at {at:?}");
    }
}

fn done(run: &Run) -> (&FinishReason, &Usage) {
    match &run.ended {
        Ended::Done(reason, usage) => (reason, usage),
        other => panic!("the request did not complete: {other:?}"),
    }
}

fn failed(code: ErrorCode, message: &str) -> Ended {
    Ended::Failed(code, message.into())
}

#[test]
fn a_request_runs_resume_prefill_rounds_and_finish_in_order_and_ends_on_the_length() {
    let mut rig = Rig::new(Script::default(), false);
    let p = prompt(700);
    let run = rig.run(&p, 12, NO_EOS);
    let (reason, usage) = done(&run);
    assert_eq!(*reason, FinishReason::Length);
    assert_eq!((usage.input_tokens, usage.output_tokens), (700, 12));
    assert_eq!(usage.reused_input_tokens, 0);
    assert_eq!(run.text, expect(&p, 12));
    assert_eq!(run.usage_events, std::slice::from_ref(usage));
    rig.assert_in_order(&[
        "resume",
        "prefill resume=0",
        "chunk first=0 count=699",
        "run t=1",
        "commit keep=1",
        "finish completed=true",
    ]);
    assert_eq!(rig.last_line(), "finish completed=true");
}

#[test]
fn the_length_limit_ends_the_request_at_exactly_that_many_tokens_whatever_the_acceptance() {
    for accept in [vec![], vec![0], vec![1, 2]] {
        for max_new in [1u32, 2, 5, 13] {
            let mut rig = Rig::new(
                Script {
                    accept: accept.clone(),
                    ..Script::default()
                },
                false,
            );
            let p = prompt(300);
            let run = rig.run(&p, max_new, NO_EOS);
            let (reason, usage) = done(&run);
            assert_eq!(*reason, FinishReason::Length, "{accept:?} {max_new}");
            assert_eq!(
                usage.output_tokens,
                u64::from(max_new),
                "{accept:?} {max_new}"
            );
            assert_eq!(
                run.text,
                expect(&p, max_new as usize),
                "{accept:?} {max_new}"
            );
        }
    }
}

#[test]
fn an_eos_inside_a_round_ends_the_request_counts_as_an_output_token_and_carries_no_text() {
    let p = prompt(300);
    let eos = greedy_continuation(*p.last().unwrap(), 5)[4];
    for accept in [vec![], vec![0]] {
        let mut rig = Rig::new(
            Script {
                accept: accept.clone(),
                ..Script::default()
            },
            false,
        );
        let run = rig.run(&p, 50, eos);
        let (reason, usage) = done(&run);
        assert_eq!(*reason, FinishReason::Stop, "{accept:?}");
        assert_eq!(
            usage.output_tokens, 5,
            "four tokens of text and the eos {accept:?}"
        );
        assert_eq!(run.text, expect(&p, 4), "{accept:?}");
    }
}

#[test]
fn partial_acceptance_commits_the_accepted_rows_of_each_round_and_never_changes_the_text() {
    let mut rig = Rig::new(
        Script {
            accept: vec![2, 0, 1, 3],
            ..Script::default()
        },
        false,
    );
    let p = prompt(300);
    let run = rig.run(&p, 40, NO_EOS);
    assert_eq!(run.text, expect(&p, 40));
    let keeps = rig.log("commit keep=");
    // the first window is the last prompt token alone; each later one is drafted by the call before it
    let first = [
        "commit keep=1",
        "commit keep=3",
        "commit keep=1",
        "commit keep=2",
        "commit keep=4",
    ];
    assert_eq!(keeps[..5], first);
    let windows = rig.log("run t=");
    assert_eq!(windows[..3], ["run t=1", "run t=4", "run t=4"]);
    assert_eq!(windows.len(), keeps.len());
}

#[test]
fn the_prefill_and_decode_durations_follow_the_clock_and_count_the_rounds() {
    let mut rig = Rig::new(
        Script {
            chunk_ms: 7,
            round_ms: 3,
            ..Script::default()
        },
        false,
    );
    let outcome = rig.serve(&prompt(1500), 12).unwrap();
    let (prefill_ms, decode_ms) = rig.stack.last_timing();
    assert_eq!(outcome.stop, ServeStop::Length);
    assert_eq!(outcome.rounds, rig.log("run t=").len());
    assert_eq!(
        outcome.rounds, 4,
        "1 + 4 + 4 + 4 rows cover 12 tokens in four rounds"
    );
    assert!(
        (prefill_ms - 14.0).abs() < 1e-6,
        "two chunks of 7 ms: {prefill_ms}"
    );
    assert!(
        (decode_ms - 12.0).abs() < 1e-6,
        "four rounds of 3 ms: {decode_ms}"
    );
}

#[test]
fn a_refused_request_and_a_cancel_before_the_first_owner_call_touch_no_owner() {
    let mut rig = Rig::new(Script::default(), false);
    let run = rig.run(&prompt(4090), 100, NO_EOS);
    let message = "prompt and output exceed configured context";
    assert_eq!(run.ended, failed(ErrorCode::ResourceExhausted, message));
    rig.cancel.store(true, Ordering::Release);
    assert_eq!(rig.run(&prompt(300), 10, NO_EOS).ended, Ended::Cancelled);
    assert!(rig.log("").is_empty(), "{:?}", rig.log(""));
}
