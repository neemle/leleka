//! A generation request: identity and sampling fields on the wire, frames mapped to events, terminal meanings.

#[allow(unused_imports)]
use super::*;

#[tokio::test(flavor = "multi_thread")]
async fn a_generation_sends_the_identity_and_every_sampling_field_and_maps_frames() {
    let server = Server::start(Some(loaded("h-1"))).await;
    server.fake.push(vec![
        Ok(text("hel")),
        Ok(text("lo")),
        Ok(Payload::Usage(usage(10, 2, 2))),
        Ok(terminal(1, "stop", true)),
    ]);
    let (backend, attached) = blocking(server.backend(), |b| b.load(descriptor(), config())).await;
    let attached = attached.unwrap();
    let request_id = id();
    let sent = request(&request_id);
    let (_backend, stream) = blocking(backend, move |b| b.start_generation(&attached, sent)).await;
    let mut stream = stream.unwrap();
    let (events, terminated) = tokio::task::spawn_blocking(move || drain(&mut stream))
        .await
        .unwrap();
    assert!(terminated);
    assert_eq!(events, mapped_events());
    assert_sent_request(&server, &request_id);
    server.finish().await;
}

/// The events the scripted frames map to.
fn mapped_events() -> Vec<GenerationEvent> {
    let counts = |output_tokens| Usage {
        input_tokens: 10,
        output_tokens,
        reused_input_tokens: 2,
    };
    let completed = GenerationTerminal::Completed {
        reason: FinishReason::Stop,
        usage: counts(3),
    };
    vec![
        GenerationEvent::TextDelta { text: "hel".into() },
        GenerationEvent::TextDelta { text: "lo".into() },
        GenerationEvent::Usage(counts(2)),
        GenerationEvent::Terminal(completed),
    ]
}

/// What the server saw: the identity and every sampling field of the request.
fn assert_sent_request(server: &Server, request_id: &str) {
    let state = server.fake.state.lock().unwrap();
    let seen = state.requests[0].clone();
    assert_eq!(seen.request_id, request_id);
    assert_eq!(seen.handle, "h-1");
    assert_eq!(seen.expected_epoch, state.epoch);
    assert_eq!(seen.prompt, "<|im_start|>user\nhi<|im_end|>\n");
    assert_eq!((seen.max_output_tokens, seen.temperature_milli), (64, 700));
    assert_eq!(seen.top_p_micro, Some(900_000));
    assert_eq!(seen.top_k, Some(20));
    assert_eq!(seen.min_p_micro, Some(50_000));
    assert_eq!(seen.repetition_penalty_micro, Some(1_100_000));
    assert_eq!(seen.frequency_penalty_micro, Some(-500_000));
    assert_eq!(seen.presence_penalty_micro, Some(250_000));
    assert_eq!(seen.penalty_last_n, Some(64));
    assert_eq!(seen.seed, Some(42));
}
#[tokio::test(flavor = "multi_thread")]
async fn failed_and_cancelled_terminals_keep_their_meaning() {
    let server = Server::start(Some(loaded("h-1"))).await;
    server.fake.push(vec![
        Ok(text("x")),
        Ok(terminal(2, "engine exploded", false)),
    ]);
    server.fake.push(vec![Ok(terminal(3, "cancelled", false))]);
    let (mut backend, attached) =
        blocking(server.backend(), |b| b.load(descriptor(), config())).await;
    let attached = attached.unwrap();
    for expected in ["failed", "cancelled"] {
        let (b, events, terminated) = generate_to_the_end(backend, &attached).await;
        backend = b;
        assert!(terminated, "{expected}");
        assert_terminal_meaning(expected, events.last().unwrap());
    }
    server.finish().await;
}

/// One generation on `backend`, read until its stream ends: the events and whether a terminal came.
async fn generate_to_the_end(
    backend: GrpcBackend,
    attached: &LoadedModel,
) -> (GrpcBackend, Vec<GenerationEvent>, bool) {
    let attached = attached.clone();
    let (backend, stream) = blocking(backend, move |b| {
        b.start_generation(&attached, request(&id()))
    })
    .await;
    let mut stream = stream.unwrap();
    let (events, terminated) = tokio::task::spawn_blocking(move || drain(&mut stream))
        .await
        .unwrap();
    (backend, events, terminated)
}

fn assert_terminal_meaning(expected: &str, last: &GenerationEvent) {
    match (expected, last) {
        ("failed", GenerationEvent::Terminal(GenerationTerminal::Failed { code, message, .. })) => {
            assert_eq!(*code, ErrorCode::ResourceExhausted);
            assert_eq!(message, "engine exploded");
        }
        ("cancelled", GenerationEvent::Terminal(GenerationTerminal::Cancelled)) => {}
        other => panic!("{other:?}"),
    }
}
