//! Moved out of the parent module by STRA-338: fn consumer_gone, fn pump.

#[allow(unused_imports)]
use super::*;

/// Completes when the consumer dropped its stream.
pub(super) async fn consumer_gone(sink: &api::GenerationSink) {
    while !sink.is_closed() {
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
}

/// Forward frames to the consumer. A transport failure or a malformed frame ends the stream
/// *without* a terminal event, which the consumer reports as a lost engine; dropping `generation`
/// afterwards asks the runtime to cancel the request.
pub(super) async fn pump(
    mut generation: RuntimeGeneration,
    sink: api::GenerationSink,
    active: Arc<Mutex<Option<ActiveRequest>>>,
) {
    let clear = |active: &Arc<Mutex<Option<ActiveRequest>>>| {
        *active.lock().expect("active lock") = None;
    };
    loop {
        // A consumer that dropped the stream is a cancellation the runtime must hear about.
        if sink.is_closed() {
            break; // dropping `generation` below sends the Cancel
        }
        let frame = tokio::select! {
            frame = generation.message() => match frame {
                Ok(Some(frame)) => frame,
                Ok(None) | Err(_) => break,
            },
            // The consumer can go away while the runtime is silent (a long prefill).
            () = consumer_gone(&sink) => break,
        };
        let Some(payload) = frame.payload else { break };
        if matches!(payload, proto::generation_frame::Payload::Accepted(_)) {
            continue;
        }
        let Ok(event) = convert::event_from_proto(payload) else {
            break;
        };
        let terminal = matches!(event, api::GenerationEvent::Terminal(_));
        // Release the active slot before the terminal is visible, so the next generation can start.
        if terminal {
            clear(&active);
        }
        if sink.emit(event).is_err() || terminal {
            return;
        }
    }
    clear(&active);
}
