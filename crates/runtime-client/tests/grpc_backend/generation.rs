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
    let (events, terminated) = tokio::task::spawn_blocking(move || drain(&mut stream)).await.unwrap();
    assert!(terminated);
    assert_eq!(
        events,
        vec![
            GenerationEvent::TextDelta { text: "hel".into() },
            GenerationEvent::TextDelta { text: "lo".into() },
            GenerationEvent::Usage(Usage {
                input_tokens: 10,
                output_tokens: 2,
                reused_input_tokens: 2
            }),
            GenerationEvent::Terminal(GenerationTerminal::Completed {
                reason: FinishReason::Stop,
                usage: Usage {
                    input_tokens: 10,
                    output_tokens: 3,
                    reused_input_tokens: 2
                }
            }),
        ]
    );
    let seen = server.fake.state.lock().unwrap().requests[0].clone();
    assert_eq!(seen.request_id, request_id);
    assert_eq!(seen.handle, "h-1");
    assert_eq!(seen.expected_epoch, server.fake.state.lock().unwrap().epoch);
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
    server.finish().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn failed_and_cancelled_terminals_keep_their_meaning() {
    let server = Server::start(Some(loaded("h-1"))).await;
    server
        .fake
        .push(vec![Ok(text("x")), Ok(terminal(2, "engine exploded", false))]);
    server.fake.push(vec![Ok(terminal(3, "cancelled", false))]);
    let (mut backend, attached) = blocking(server.backend(), |b| b.load(descriptor(), config())).await;
    let attached = attached.unwrap();
    for expected in ["failed", "cancelled"] {
        let (b, stream) = {
            let attached = attached.clone();
            blocking(backend, move |b| b.start_generation(&attached, request(&id()))).await
        };
        backend = b;
        let mut stream = stream.unwrap();
        let (events, terminated) = tokio::task::spawn_blocking(move || drain(&mut stream)).await.unwrap();
        assert!(terminated, "{expected}");
        match (expected, events.last().unwrap()) {
            ("failed", GenerationEvent::Terminal(GenerationTerminal::Failed { code, message, .. })) => {
                assert_eq!(*code, ErrorCode::ResourceExhausted);
                assert_eq!(message, "engine exploded");
            }
            ("cancelled", GenerationEvent::Terminal(GenerationTerminal::Cancelled)) => {}
            other => panic!("{other:?}"),
        }
    }
    server.finish().await;
}
