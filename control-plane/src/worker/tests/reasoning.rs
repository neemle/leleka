//! Reasoning-budget wrap-up through the supervisor.

use super::{Event, Path, Supervised, WorkerState, budget_request, fixture_config, scratch, supervise, wait_for, wire};

/// A supervised mock engine in budget mode, logging its requests under a scratch directory.
async fn budget_worker(name: &str) -> (Supervised, std::path::PathBuf) {
    let dir = scratch(name);
    let mut config = fixture_config("budget", 5);
    config.args.push(dir.to_string_lossy().into_owned());
    let worker = supervise(config);
    wait_for(&worker.status, WorkerState::Ready).await;
    (worker, dir)
}

fn tokens_of(events: &[Event]) -> Vec<u32> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::Token(id) => Some(*id),
            _ => None,
        })
        .collect()
}

fn request_count(dir: &Path) -> usize {
    std::fs::read_to_string(dir.join("requests"))
        .unwrap()
        .lines()
        .count()
}

fn done_of(events: &[Event]) -> &wire::Done {
    let Some(Event::Done(done)) = events.last() else {
        panic!("expected DONE")
    };
    done
}

/// DONE after the wrap-up: totals over both passes, the prompt of the caller, the stop finish.
fn assert_wrap_up_totals(done: &wire::Done) {
    assert_eq!(done.generated, 7);
    assert_eq!(
        done.prompt_tokens, 2,
        "the caller's prompt, not the re-read prefix"
    );
    assert_eq!(done.reused, Some(0));
    assert_eq!(done.finish, wire::Finish::Stop);
    assert_eq!((done.prompt_ms, done.decode_ms), (4.0, 6.0));
    assert_eq!((done.expert_hits, done.expert_lookups), (Some(5), Some(10)));
}

#[tokio::test]
async fn reasoning_budget_wraps_up_and_continues_from_the_prefix() {
    let (worker, dir) = budget_worker("budget").await;
    let events = worker.generate(budget_request(40)).await.unwrap();
    // Tokens 34 and 35 came after the budget point and are discarded; the wrap-up text is
    // delivered as generated tokens, then the continuation.
    assert_eq!(tokens_of(&events), vec![31, 32, 33, 90, 91, 40, 41]);
    let progress: Vec<_> = events
        .iter()
        .filter(|e| matches!(e, Event::PromptProgress { .. }))
        .collect();
    assert_eq!(
        progress.len(),
        1,
        "only the first pass reports prompt progress"
    );
    assert_wrap_up_totals(done_of(&events));
    assert_eq!(request_count(&dir), 2);
    let metrics = worker.status.read().await.metrics;
    assert_eq!((metrics.started, metrics.completed), (1, 1));
    assert_eq!(metrics.done_generated_tokens, 7);
    worker.shutdown().await;
    std::fs::remove_dir_all(dir).unwrap();
}

#[tokio::test]
async fn reasoning_budget_without_room_to_answer_ends_as_length() {
    let (worker, dir) = budget_worker("budget-length").await;
    let events = worker.generate(budget_request(5)).await.unwrap();
    assert_eq!(
        tokens_of(&events),
        vec![31, 32, 33],
        "no wrap-up fits: nothing is appended"
    );
    let done = done_of(&events);
    assert_eq!((done.generated, done.finish), (3, wire::Finish::Length));
    assert_eq!(request_count(&dir), 1);
    worker.shutdown().await;
    std::fs::remove_dir_all(dir).unwrap();
}
