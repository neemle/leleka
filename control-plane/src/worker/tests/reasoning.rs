//! Reasoning-budget wrap-up through the supervisor.

use super::*;

#[tokio::test]
async fn reasoning_budget_wraps_up_and_continues_from_the_prefix() {
    let dir = scratch("budget");
    let mut config = fixture_config("budget", 5);
    config.args.push(dir.to_string_lossy().into_owned());
    let worker = supervise(config);
    wait_for(&worker.status, WorkerState::Ready).await;
    let events = worker.generate(budget_request(40)).await.unwrap();
    let tokens: Vec<u32> = events
        .iter()
        .filter_map(|e| match e {
            Event::Token(id) => Some(*id),
            _ => None,
        })
        .collect();
    // Tokens 34 and 35 came after the budget point and are discarded; the wrap-up text is
    // delivered as generated tokens, then the continuation.
    assert_eq!(tokens, vec![31, 32, 33, 90, 91, 40, 41]);
    let progress: Vec<_> = events
        .iter()
        .filter(|e| matches!(e, Event::PromptProgress { .. }))
        .collect();
    assert_eq!(
        progress.len(),
        1,
        "only the first pass reports prompt progress"
    );
    let Some(Event::Done(done)) = events.last() else {
        panic!("expected DONE")
    };
    assert_eq!(done.generated, 7);
    assert_eq!(
        done.prompt_tokens, 2,
        "the caller's prompt, not the re-read prefix"
    );
    assert_eq!(done.reused, Some(0));
    assert_eq!(done.finish, wire::Finish::Stop);
    assert_eq!((done.prompt_ms, done.decode_ms), (4.0, 6.0));
    assert_eq!((done.expert_hits, done.expert_lookups), (Some(5), Some(10)));
    assert_eq!(
        std::fs::read_to_string(dir.join("requests"))
            .unwrap()
            .lines()
            .count(),
        2
    );
    let metrics = worker.status.read().await.metrics;
    assert_eq!((metrics.started, metrics.completed), (1, 1));
    assert_eq!(metrics.done_generated_tokens, 7);
    worker.shutdown().await;
    std::fs::remove_dir_all(dir).unwrap();
}

#[tokio::test]
async fn reasoning_budget_without_room_to_answer_ends_as_length() {
    let dir = scratch("budget-length");
    let mut config = fixture_config("budget", 5);
    config.args.push(dir.to_string_lossy().into_owned());
    let worker = supervise(config);
    wait_for(&worker.status, WorkerState::Ready).await;
    let events = worker.generate(budget_request(5)).await.unwrap();
    let tokens: Vec<u32> = events
        .iter()
        .filter_map(|e| match e {
            Event::Token(id) => Some(*id),
            _ => None,
        })
        .collect();
    assert_eq!(
        tokens,
        vec![31, 32, 33],
        "no wrap-up fits: nothing is appended"
    );
    let Some(Event::Done(done)) = events.last() else {
        panic!("expected DONE")
    };
    assert_eq!((done.generated, done.finish), (3, wire::Finish::Length));
    assert_eq!(
        std::fs::read_to_string(dir.join("requests"))
            .unwrap()
            .lines()
            .count(),
        1
    );
    worker.shutdown().await;
    std::fs::remove_dir_all(dir).unwrap();
}
