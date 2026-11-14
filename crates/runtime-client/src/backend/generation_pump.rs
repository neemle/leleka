//! The pump that forwards one generation from the runtime to the consumer: it reads frames, converts them to events,
//! notices a consumer that dropped its stream, and ends the stream without a terminal event on a transport failure or
//! a malformed frame.

use super::{ActiveRequest, Arc, Mutex, RuntimeGeneration, api, convert, proto};

/// Completes when the consumer dropped its stream.
pub(super) async fn consumer_gone(sink: &api::GenerationSink) {
    while !sink.is_closed() {
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
}

/// The next frame of the runtime, or none when the stream failed or ended, or the consumer went away while the
/// runtime is silent (a long prefill).
async fn next_frame(
    generation: &mut RuntimeGeneration,
    sink: &api::GenerationSink,
) -> Option<proto::GenerationFrame> {
    tokio::select! {
        frame = generation.message() => match frame {
            Ok(Some(frame)) => Some(frame),
            Ok(None) | Err(_) => None,
        },
        () = consumer_gone(sink) => None,
    }
}

/// The next event for the consumer; none when the stream ends or breaks first, or the consumer is gone.
async fn next_event(
    generation: &mut RuntimeGeneration,
    sink: &api::GenerationSink,
) -> Option<api::GenerationEvent> {
    loop {
        // A consumer that dropped the stream is a cancellation the runtime must hear about.
        if sink.is_closed() {
            return None; // dropping `generation` afterwards sends the Cancel
        }
        let frame = next_frame(generation, sink).await?;
        let payload = frame.payload?;
        if matches!(payload, proto::generation_frame::Payload::Accepted(_)) {
            continue;
        }
        return convert::event_from_proto(payload).ok();
    }
}

fn clear_active(active: &Mutex<Option<ActiveRequest>>) {
    *active.lock().expect("active lock") = None;
}

/// Forward frames to the consumer. A transport failure or a malformed frame ends the stream
/// *without* a terminal event, which the consumer reports as a lost engine; dropping `generation`
/// afterwards asks the runtime to cancel the request.
pub(super) async fn pump(
    mut generation: RuntimeGeneration,
    sink: api::GenerationSink,
    active: Arc<Mutex<Option<ActiveRequest>>>,
) {
    while let Some(event) = next_event(&mut generation, &sink).await {
        let terminal = matches!(event, api::GenerationEvent::Terminal(_));
        // Release the active slot before the terminal is visible, so the next generation can start.
        if terminal {
            clear_active(&active);
        }
        if sink.emit(event).is_err() || terminal {
            return;
        }
    }
    clear_active(&active);
}
