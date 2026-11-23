//! The request clocks of the backend on a manual clock (STRA-338 S14): the terminal publication deadline, the
//! prefill/decode accounting of the measurement recorder and the clock reads of the source verification.

use super::{
    BACKPRESSURE_TIMEOUT, Clock, ContractError, Duration, EvaluationMeasurement, FinishReason, GenerationEvent,
    GenerationFailure, GenerationSink, GenerationTerminal, NativeBackendConfig, Usage, emit_event, emit_terminal,
    measurement, verify_sources_parallel,
};
use leleka_obs::time::ManualClock;

fn completed() -> GenerationTerminal {
    GenerationTerminal::Completed {
        reason: FinishReason::Stop,
        usage: Usage { input_tokens: 1, output_tokens: 1, reused_input_tokens: 0 },
    }
}

fn filler() -> GenerationEvent {
    GenerationEvent::TextDelta { text: "x".into() }
}

#[test]
fn a_terminal_with_room_is_published_after_one_clock_read() {
    let (sink, mut stream) = GenerationSink::bounded_channel(2).unwrap();
    let clock = ManualClock::ticking(Duration::from_secs(10));
    let before = clock.now();
    assert!(emit_terminal(&sink, completed(), &clock).is_ok());
    // the clock moved once for the publication and once for the reading below
    assert_eq!(clock.now() - before, Duration::from_secs(20));
    assert!(matches!(stream.recv(), Ok(Some(GenerationEvent::Terminal(_)))));
}

#[test]
fn a_terminal_that_meets_a_full_queue_gives_up_when_the_clock_passes_the_backpressure_limit() {
    let (sink, _stream) = GenerationSink::bounded_channel(1).unwrap();
    sink.try_emit(filler()).unwrap();
    // 10 s per reading: the start (0), then 10 s and 20 s are inside the 30 s limit, 30 s is not
    let clock = ManualClock::ticking(BACKPRESSURE_TIMEOUT / 3);
    let result = emit_terminal(&sink, completed(), &clock);
    assert!(matches!(result, Err(ContractError::GenerationBackpressure)), "{result:?}");
}

#[test]
fn a_terminal_waits_while_the_clock_stands_inside_the_limit_and_goes_through_when_the_reader_frees_a_slot() {
    let (sink, mut stream) = GenerationSink::bounded_channel(1).unwrap();
    sink.try_emit(filler()).unwrap();
    let clock = ManualClock::new();
    let reader = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(30));
        let first = stream.recv();
        let second = stream.recv();
        (first, second)
    });
    // the clock never moves, so only the reader can end the wait
    assert!(emit_terminal(&sink, completed(), &clock).is_ok());
    let (first, second) = reader.join().unwrap();
    assert!(matches!(first, Ok(Some(GenerationEvent::TextDelta { .. }))));
    assert!(matches!(second, Ok(Some(GenerationEvent::Terminal(_)))));
}

#[test]
fn an_event_that_meets_a_full_queue_gives_up_at_the_backpressure_limit_but_a_cancel_wins_first() {
    let (sink, _stream) = GenerationSink::bounded_channel(1).unwrap();
    sink.try_emit(filler()).unwrap();
    let clock = ManualClock::ticking(BACKPRESSURE_TIMEOUT / 3);
    let result = emit_event(&sink, &|| false, &clock, filler());
    assert!(matches!(result, Err(GenerationFailure::Backend(_))), "the limit is a backend refusal");
    let rounds = std::cell::Cell::new(0);
    let cancel_on_second = || {
        rounds.set(rounds.get() + 1);
        rounds.get() >= 2
    };
    let slow = ManualClock::new();
    let result = emit_event(&sink, &cancel_on_second, &slow, filler());
    assert!(matches!(result, Err(GenerationFailure::Cancelled)));
    assert_eq!(rounds.get(), 2, "one wait of 5 ms on a clock that never reaches the limit, then the cancel");
}

fn finished_request(clock: &ManualClock, prefill_ms: u64, decode_ms: u64) -> EvaluationMeasurement {
    let mut record = measurement::Recorder::with_clock(&[4, 5, 4], 1, clock.clone());
    clock.advance_ms(prefill_ms);
    record.prefilled();
    record.token(7);
    clock.advance_ms(decode_ms);
    record.decoded();
    let counts = measurement::CacheCounts {
        expert_hits: 0,
        expert_misses: 0,
        expert_source_bytes: 0,
        expert_upload_bytes: 0,
        expert_eviction_bytes: 0,
        dense_hits: 0,
        dense_source_bytes: 0,
        dense_upload_bytes: 0,
    };
    let caches = measurement::CacheSpan { before: counts, after: counts };
    record
        .finish(
            caches,
            measurement::RequestEnding { is_completed: true, is_stopped: true, is_terminal_published: true },
            Some((3, 1, 0)),
        )
        .expect("complete record")
}

#[test]
fn the_recorder_measures_prefill_from_its_start_and_decode_from_the_end_of_prefill() {
    let clock = ManualClock::new();
    let measured = finished_request(&clock, 120, 300);
    assert_eq!(measured.prefill, Duration::from_millis(120));
    assert_eq!(measured.decode, Duration::from_millis(300));
}

#[test]
fn two_recorders_on_one_clock_do_not_see_each_others_start() {
    let clock = ManualClock::new();
    clock.advance_ms(5000);
    let measured = finished_request(&clock, 7, 11);
    assert_eq!((measured.prefill, measured.decode), (Duration::from_millis(7), Duration::from_millis(11)));
}

#[test]
fn source_verification_reads_the_clock_once_per_phase_and_reports_missing_files_as_refusals() {
    let config = NativeBackendConfig {
        shard0: "absent-shard0.gguf".into(),
        shard1: "absent-shard1.gguf".into(),
        gpu_device_ordinal: 0,
        gpu_budget_bytes: 0,
        context_tokens: 0,
        kar_ple_source: None,
        kar_ple_inherited: None,
        mtp_source: None,
        kar_expert_source: None,
        experimental: Default::default(),
        verification: Default::default(),
    };
    let clock = ManualClock::ticking(Duration::from_secs(1));
    let before = clock.now();
    let sources = verify_sources_parallel(&config, false, &clock);
    assert!(sources.shard0.is_err() && sources.shard1.is_err() && sources.kar.is_none());
    // the wall of the whole step, shard 1 and shard 0: three readings, plus the one below
    assert_eq!(clock.now() - before, Duration::from_secs(4));
}
