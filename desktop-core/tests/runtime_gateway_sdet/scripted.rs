//! The scripted generation thread of the literal backend of the runtime gateway tests.

use crate::harness::{Behavior, Facts, PRIVATE_ERROR};
use leleka_backend_api as api;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

/// What the generation thread of the literal backend emits for one scripted behavior.
pub(super) fn script_generation(sink: api::GenerationSink, facts: Arc<Facts>, behavior: Behavior) {
    if matches!(behavior, Behavior::MissingTerminal) {
        return;
    }
    let _ = sink.emit(api::GenerationEvent::TextDelta {
        text: "Літерал".into(),
    });
    if matches!(behavior, Behavior::WaitForCancel) {
        let end = Instant::now() + Duration::from_secs(5);
        while !facts.cancelled.load(Ordering::SeqCst) && Instant::now() < end {
            std::thread::sleep(Duration::from_millis(2));
        }
        let _ = sink.cancel();
    } else if matches!(behavior, Behavior::AcceptedFailure) {
        let _ = sink.fail(api::ErrorCode::BackendUnavailable, PRIVATE_ERROR, true);
    } else {
        complete_with_usage(&sink, behavior);
    }
}

fn complete_with_usage(sink: &api::GenerationSink, behavior: Behavior) {
    let usage = api::Usage {
        input_tokens: 7,
        output_tokens: 1,
        reused_input_tokens: 0,
    };
    let _ = sink.emit(api::GenerationEvent::Usage(usage.clone()));
    let reason = if matches!(behavior, Behavior::ToolReason) {
        api::FinishReason::ToolCalls
    } else {
        api::FinishReason::Stop
    };
    let _ = sink.complete(reason, usage);
}
