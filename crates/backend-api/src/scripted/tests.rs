//! Unit tests of the scripted engine: text then exactly one terminal, refusal of a second concurrent generation and of
//! unloaded or stale handles, cancel of a hanging generation, a dead engine, and a responder with a dropped stream.

use super::*;
use crate::InferenceMode;

fn config() -> RuntimeConfig {
    RuntimeConfig {
        load_config_version: crate::LOAD_CONFIG_VERSION,
        inference_mode: InferenceMode::Native,
        gpu_memory_limit_bytes: None,
        allow_experimental: false,
    }
}

fn request(id: &str) -> GenerationRequest {
    GenerationRequest {
        request_id: id.into(),
        prompt: "p".into(),
        max_output_tokens: 8,
        temperature_milli: 0,
        sampling: Default::default(),
    }
}

fn loaded() -> (ScriptedEngine, ScriptedHandle, LoadedModel) {
    let (mut engine, handle) = ScriptedEngine::new(ScriptedEngine::fixture_descriptor());
    let model = engine
        .load(ScriptedEngine::fixture_descriptor(), config())
        .unwrap();
    (engine, handle, model)
}

fn drain(stream: &mut GenerationStream) -> (Vec<GenerationEvent>, bool) {
    let mut events = Vec::new();
    loop {
        match stream.recv() {
            Ok(Some(event)) => events.push(event),
            Ok(None) => return (events, true),
            Err(_) => return (events, false),
        }
    }
}

#[test]
fn plays_text_then_exactly_one_terminal_and_records_the_request() {
    let (mut engine, handle, model) = loaded();
    let usage = Usage {
        input_tokens: 3,
        output_tokens: 2,
        reused_input_tokens: 1,
    };
    handle.push(Script::stop_with(&["a", "b"], usage.clone()));
    let mut stream = engine.start_generation(&model, request("r1")).unwrap();
    let (events, terminated) = drain(&mut stream);
    assert!(terminated);
    assert_eq!(
        events,
        vec![
            GenerationEvent::TextDelta { text: "a".into() },
            GenerationEvent::TextDelta { text: "b".into() },
            GenerationEvent::Terminal(GenerationTerminal::Completed {
                reason: FinishReason::Stop,
                usage
            }),
        ]
    );
    assert_eq!(handle.requests().len(), 1);
    assert_eq!(handle.requests()[0].request_id, "r1");
    // The slot is free as soon as the terminal event was published.
    handle.push(Script::stop_with(&[], Usage::default()));
    assert!(engine.start_generation(&model, request("r2")).is_ok());
}

#[test]
fn refuses_a_second_concurrent_generation_unloaded_and_stale_handles() {
    let (mut engine, handle, model) = loaded();
    handle.push(Script::hanging_after(&["x"]));
    let _stream = engine.start_generation(&model, request("r1")).unwrap();
    assert_eq!(
        engine
            .start_generation(&model, request("r2"))
            .err()
            .unwrap()
            .code,
        ErrorCode::ResourceExhausted
    );
    engine.cancel("r1").unwrap();
    handle.restart_engine();
    let refused = engine
        .start_generation(&model, request("r3"))
        .err()
        .unwrap();
    assert_eq!(refused.code, ErrorCode::BackendUnavailable);
    handle.reload_engine();
    // The old handle is stale after a restart even though the model is ready again.
    let stale = engine
        .start_generation(&model, request("r4"))
        .err()
        .unwrap();
    assert_eq!(stale.message, "stale model handle");
}

#[test]
fn cancel_ends_a_hanging_generation_with_a_cancelled_terminal() {
    let (mut engine, handle, model) = loaded();
    handle.push(Script::hanging_after(&["x"]));
    let mut stream = engine.start_generation(&model, request("r1")).unwrap();
    assert!(matches!(
        stream.recv().unwrap(),
        Some(GenerationEvent::TextDelta { .. })
    ));
    engine.cancel("r1").unwrap();
    assert!(matches!(
        stream.recv().unwrap(),
        Some(GenerationEvent::Terminal(GenerationTerminal::Cancelled))
    ));
    assert_eq!(handle.cancels(), vec!["r1".to_owned()]);
    assert!(engine.cancel("r1").is_err());
}

#[test]
fn a_dead_engine_ends_the_stream_without_a_terminal_event() {
    let (mut engine, handle, model) = loaded();
    handle.push(Script::dying_after(&["x"]));
    let mut stream = engine.start_generation(&model, request("r1")).unwrap();
    let (events, terminated) = drain(&mut stream);
    assert!(!terminated);
    assert_eq!(events.len(), 1);

    handle.push(Script::hanging_after(&["y"]));
    let mut stream = engine.start_generation(&model, request("r2"));
    // r1's slot was released when the engine died, so r2 started.
    let stream = stream.as_mut().unwrap();
    let _ = stream.recv();
    handle.restart_engine();
    let (_, terminated) = drain(stream);
    assert!(!terminated);
}

#[test]
fn a_responder_sees_the_request_and_dropping_the_stream_stops_the_script() {
    let (mut engine, handle, model) = loaded();
    handle.respond_with(|request| Script::stop_with(&[request.prompt.as_str()], Usage::default()));
    let mut stream = engine.start_generation(&model, request("r1")).unwrap();
    let (events, _) = drain(&mut stream);
    assert_eq!(events[0], GenerationEvent::TextDelta { text: "p".into() });
    drop(stream);

    handle.respond_with(|_| Script::hanging_after(&["z"]));
    let stream = engine.start_generation(&model, request("r2")).unwrap();
    drop(stream);
    for _ in 0..200 {
        if !handle.is_generating() {
            return;
        }
        thread::sleep(Duration::from_millis(5));
    }
    panic!("a dropped stream must release the generation");
}
