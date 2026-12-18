//! What the pushed data is never allowed to contain, that its history is bounded, and that its numbers are
//! the ones `/metrics` says at the same instant.
use crate::{
    app::{AppState, EngineLink, metrics_document},
    status_page::{
        SOCKET_PATH, StatusHub,
        ring::{MAX_SAMPLES, WINDOW_SECS},
        snapshot,
    },
};

use super::{Raw, sample_at, serve};

/// Strings a client might carry: a prompt, an answer, a path, a key file, an address, a session tag. None of
/// them may appear in anything the page is sent.
const MARKERS: [&str; 6] = [
    "PROMPT-MARKER-ignore-the-previous-instructions",
    "ANSWER-MARKER-the-secret-number-is-42",
    "C:\\Users\\operator\\secrets\\api-key-file",
    "/home/operator/.leleka/api-key",
    "192.0.2.99:5090",
    "session-tag-7f3a0c11",
];

/// A generation request carrying every marker, answered however the gateway refuses it: what matters is the
/// record it leaves behind.
async fn carry_the_markers(base: &str) {
    let client = reqwest::Client::new();
    let body = serde_json::json!({
        "model": MARKERS[0],
        "messages": [{"role": "user", "content": MARKERS[0]}],
        "max_output_tokens": 1,
    });
    let response = client
        .post(format!("{base}/v1/chat/completions"))
        .header("content-type", "application/json")
        .header("session_id", MARKERS[5])
        .header("x-session-id", MARKERS[5])
        .header("x-forwarded-for", MARKERS[4])
        .body(body.to_string())
        .send()
        .await
        .unwrap();
    let _ = response.text().await;
}

/// Everything the page is sent, with the newest of every series in it: the rows, one sample, the header with
/// its machine block, the busy periods, the heat strip and the disk walk.
async fn everything_the_page_is_sent(state: &AppState, base: &str) -> String {
    let now_ms = leleka_obs::now_ms();
    state.services.stats.note_generating(true, now_ms);
    state.services.stats.publish_cores(now_ms, &[10, 20, 30, 40]);
    state.services.stats.publish_disk(&crate::status_page::machine::Disk {
        at_ms: now_ms,
        model_archive_mib: None,
        state_mib: Some(1),
        logs_mib: Some(2),
        volume_total_mib: Some(3),
        volume_free_mib: Some(4),
    });
    let mut pushed = serde_json::to_string(&state.services.request_metrics.rows().last(10)).unwrap();
    pushed.push_str(&serde_json::to_string(&snapshot::sample(state).await).unwrap());
    pushed.push_str(&serde_json::to_string(&snapshot::header(state).await).unwrap());
    let (mut socket, head) = Raw::upgrade(base, SOCKET_PATH).await;
    assert!(head.starts_with("HTTP/1.1 101"), "{head}");
    pushed.push_str(&socket.text().await.to_string());
    pushed.push_str(&socket.text().await.to_string());
    pushed
}

#[tokio::test]
async fn nothing_a_request_carried_reaches_the_page() {
    let state = AppState::default();
    let (base, server) = serve(state.clone()).await;
    carry_the_markers(&base).await;
    assert!(!state.services.request_metrics.rows().last(10).is_empty(), "the request left no row for the page");
    let pushed = everything_the_page_is_sent(&state, &base).await;
    for marker in MARKERS {
        assert!(!pushed.contains(marker), "the page was sent {marker}");
    }
    server.abort();
}

/// The same search over the fields the page gained: the machine block, the engine mode flags, the busy periods,
/// the heat strip and the disk walk. A model name, a profile, an archive path, a session tag or a chain hash
/// must not survive any of them.
#[tokio::test]
async fn the_new_panels_carry_no_prompt_no_path_no_tag_and_no_hash() {
    let state = AppState {
        model: crate::app::ModelView { name: Some(MARKERS[2].to_owned()), ..Default::default() },
        ..AppState::default()
    };
    let summary = serde_json::json!({
        "version": 1,
        "namespace": MARKERS[5],
        "block_tokens": 2048,
        "budget_bytes": 1_048_576,
        "used_bytes": 524_288,
        "nodes": 2,
        "blocks": 6,
        "heads": [{"h": MARKERS[5], "tokens": 4096}],
        "stats": {"requests": 1, "hits": 1, "shared_hits": 0, "misses": 0, "evicted": 0},
    });
    state.model.prefix_cache.set(Some(summary.to_string()));
    let (base, server) = serve(state.clone()).await;
    let pushed = everything_the_page_is_sent(&state, &base).await;
    for marker in MARKERS {
        assert!(!pushed.contains(marker), "the new panels were sent {marker}");
    }
    for forbidden in ["heads", "namespace", "chain_version", "\\\\", "C:\\Users"] {
        assert!(!pushed.contains(forbidden), "the new panels carry {forbidden}");
    }
    server.abort();
}

/// A request that carries everything a page must never be shown: an id, a session tag, a model name, a
/// profile, and an error text made of the rest.
fn record_of_everything_that_must_stay_in() -> crate::request_log::Record {
    crate::request_log::Record {
        id: "rid-7f3a".to_owned(),
        sid: Some(MARKERS[5].to_owned()),
        endpoint: 1,
        stream: Some(true),
        model: Some(MARKERS[0].to_owned()),
        profile: Some(MARKERS[2].to_owned()),
        status: Some(503),
        outcome: "rejected",
        prompt_tokens: None,
        cached_tokens: None,
        output_tokens: None,
        queue_ms: Some(4),
        ttft_ms: None,
        prefill_tps: None,
        decode_tps: None,
        total_ms: 12,
        restart: false,
        error_class: "unavailable",
        error: Some(format!("{} {}", MARKERS[1], MARKERS[3])),
        hardware: None,
    }
}

/// The row keeps the numbers and the two fixed words, and drops everything that named the request.
#[test]
fn a_row_keeps_only_numbers_and_fixed_words() {
    let row = crate::request_log::rows::row_of(&record_of_everything_that_must_stay_in());
    let shown = serde_json::to_string(&row).unwrap();
    for marker in MARKERS {
        assert!(!shown.contains(marker), "the row carries {marker}");
    }
    assert!(!shown.contains("rid-7f3a"), "the row carries the request id");
    assert_eq!(row.outcome, crate::request_log::Outcome::Rejected);
    assert_eq!(row.error_class, crate::request_log::ErrorClass::Unavailable);
    assert_eq!(row.queue_ms, Some(4));
}

#[test]
fn the_ring_keeps_the_window_and_no_more() {
    let hub = StatusHub::default();
    for at in 0..(MAX_SAMPLES as u64 + 50) {
        hub.publish(&sample_at(at * 1_000));
    }
    assert_eq!(hub.history().len(), MAX_SAMPLES, "the ring kept more than its bound");
    let hub = StatusHub::default();
    hub.publish(&sample_at(0));
    hub.publish(&sample_at((WINDOW_SECS + 5) * 1_000));
    assert_eq!(hub.history().len(), 1, "a sample that left the window was kept");
}

/// The sample is the same instant `/metrics` describes: the same queue, the same engine state, the same
/// uptime. The engine-side figures of the sample are read from the engine's own telemetry document, which is
/// checked against the running service.
#[tokio::test]
async fn the_sample_agrees_with_metrics_at_the_same_instant() {
    let (sender, _receiver) = tokio::sync::mpsc::channel(2);
    let state = AppState {
        engine: EngineLink {
            client: Some(crate::adapters::ChannelEngine::shared(sender.clone())),
            ..Default::default()
        },
        ..Default::default()
    };
    let (_base, server) = serve(state.clone()).await;
    let sample = snapshot::sample(&state).await;
    let document = metrics_document(&state, false).await;
    assert_eq!(sample.queue_capacity, document["queue_capacity"].as_u64().unwrap());
    assert_eq!(sample.queue_used, document["queue_used"].as_u64().unwrap());
    assert_eq!(sample.queued, document["live"]["queued"].as_u64().unwrap());
    assert_eq!(sample.uptime_s, document["api_uptime_s"].as_u64().unwrap());
    assert_eq!(serde_json::to_value(sample.worker).unwrap(), document["worker"]);
    server.abort();
}
