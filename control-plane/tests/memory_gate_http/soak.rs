//! Soak: mixed requests with pressure flips keep threads, descriptors and memory flat.

use crate::harness::{Stack, request, usage};
use leleka_backend_api::ErrorCode;
use leleka_backend_api::scripted::Script;
use leleka_memory::RealProc;
use leleka_memory::census::{Census, Tolerances, check_flat};
use std::time::Duration;

/// Deterministic mix without a random-number dependency.
fn pick(i: u64) -> u64 {
    i.wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407)
        >> 33
}

/// What the soak did, per kind of request.
#[derive(Default)]
struct Tally {
    served: u64,
    refused: u64,
    abandoned: u64,
    failed: u64,
}

/// The pressure level flips: reject for 12 of every 60 requests, shed for 12 more.
fn level_at(phase: u64) -> &'static str {
    if phase >= 48 {
        "reject"
    } else if phase >= 36 {
        "shed"
    } else {
        "normal"
    }
}

/// Every kind of request is refused up front and never reaches the engine.
async fn refuse(stack: &Stack, i: u64) {
    let r = stack.post(&request(pick(i).is_multiple_of(2))).await;
    assert_eq!(r.status().as_u16(), 503, "request {i}");
    assert!(r.headers().get("retry-after").is_some());
    let _ = r.bytes().await.unwrap();
}

async fn serve_buffered(stack: &Stack, i: u64) {
    stack
        .engine
        .push(Script::stop_with(&["ok ", "done"], usage()));
    let r = stack.post(&request(false)).await;
    assert_eq!(r.status().as_u16(), 200, "request {i}");
    let _ = r.bytes().await.unwrap();
}

async fn serve_streamed(stack: &Stack, i: u64) {
    stack
        .engine
        .push(Script::stop_with(&["ok ", "done"], usage()));
    let r = stack.post(&request(true)).await;
    assert_eq!(r.status().as_u16(), 200, "request {i}");
    let text = r.text().await.unwrap();
    assert!(text.contains("response.completed"), "request {i}: {text}");
}

/// The client walks away mid-stream.
async fn abandon_stream(stack: &Stack, i: u64) {
    stack.engine.push(Script::hanging_after(&["start"]));
    let mut r = stack.post(&request(true)).await;
    assert_eq!(r.status().as_u16(), 200, "request {i}");
    let mut seen = String::new();
    while !seen.contains("response.output_text.delta") {
        match tokio::time::timeout(Duration::from_secs(10), r.chunk())
            .await
            .unwrap()
            .unwrap()
        {
            Some(chunk) => seen.push_str(&String::from_utf8_lossy(&chunk)),
            None => break,
        }
    }
    drop(r);
    tokio::time::timeout(Duration::from_secs(10), async {
        while stack.engine.is_generating() {
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    })
    .await
    .expect("an abandoned stream was never cancelled in the engine");
}

/// An engine-side failure: the request ends as a failure, the worker lives on.
async fn fail_in_engine(stack: &Stack, i: u64) {
    stack.engine.push(Script::failing_after(
        &["a"],
        ErrorCode::Internal,
        "scripted failure",
    ));
    let r = stack.post(&request(false)).await;
    let status = r.status().as_u16();
    assert!(status == 502 || status == 503, "request {i}: {status}");
    let _ = r.bytes().await.unwrap();
}

async fn mixed_request(stack: &Stack, i: u64, tally: &mut Tally) {
    match pick(i) % 5 {
        0 | 1 => {
            serve_buffered(stack, i).await;
            tally.served += 1;
        }
        2 => {
            serve_streamed(stack, i).await;
            tally.served += 1;
        }
        3 => {
            abandon_stream(stack, i).await;
            tally.abandoned += 1;
        }
        _ => {
            fail_in_engine(stack, i).await;
            tally.failed += 1;
        }
    }
}

/// Runs `total` requests through the phases of the mix, sampling the process every fifth request.
async fn run_mix(stack: &Stack, total: u64) -> (Vec<Census>, Tally) {
    let mut series: Vec<Census> = Vec::new();
    let mut tally = Tally::default();
    for i in 0..total {
        let phase = i % 60;
        let level = level_at(phase);
        if phase == 0 || phase == 36 || phase == 48 {
            stack.set_level(level).await;
        }
        if level == "reject" {
            refuse(stack, i).await;
            tally.refused += 1;
        } else {
            mixed_request(stack, i, &mut tally).await;
        }
        if i % 5 == 4 {
            series.push(Census::take(&RealProc));
        }
    }
    (series, tally)
}

/// drain: the engine ends idle, nothing queued
async fn wait_engine_idle(stack: &Stack) {
    tokio::time::timeout(Duration::from_secs(10), async {
        while stack.engine.is_generating() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("the engine never went idle");
}

fn assert_flat_and_exercised(series: &[Census], warmup: usize, tally: Tally) {
    let tolerances = Tolerances {
        rss: 96 << 20,
        threads: 3,
        fds: 6,
        ..Tolerances::default()
    };
    let flat = check_flat(series, warmup, &tolerances);
    let Tally {
        served,
        refused,
        abandoned,
        failed,
    } = tally;
    eprintln!(
        "soak: served={served} refused={refused} abandoned={abandoned} failed={failed}\n{flat}"
    );
    assert!(
        served > 100 && refused > 20 && abandoned > 20,
        "the mix did not exercise every path"
    );
    assert!(flat.ok, "{flat}");
}

#[tokio::test]
async fn soak_mixed_requests_with_pressure_flips_keep_threads_descriptors_and_memory_flat() {
    let stack = Stack::start("mg-soak").await;
    let (series, tally) = run_mix(&stack, 600).await;
    wait_engine_idle(&stack).await;
    assert_flat_and_exercised(&series, 20, tally);
    stack.finish().await;
}
