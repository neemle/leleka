//! The life of one generation in the runtime RPC server: the guards that release the slot or close admission when a
//! caller disappears, cancel-and-drain, the settle rule (the slot is released only for a terminal the backend really
//! sent), and the pump that turns backend events into bounded gRPC frames.

use super::{
    AcceptanceGuard, Arc, Context, FRAME_LIMIT, GenerationResponse, Inner, LifecycleGuard, Message, Pin, Poll, Status,
    Stream, api, event_to_proto, mpsc, proto, publish,
};

pub(super) fn clear_active(inner: &Inner, id: &str) {
    if let Ok(mut state) = inner.state.lock()
        && state.active.as_deref() == Some(id)
    {
        state.active = None;
        publish(inner, &mut state);
    }
}
impl Drop for LifecycleGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        if let Ok(mut state) = self.inner.state.lock()
            && let Some(operation) = state.operations.get_mut(&self.operation_id)
            && operation.result.state == proto::operation_result::State::Accepted as i32
        {
            // Only this worker's own, still-unresolved operation is ended.
            operation.result.state = proto::operation_result::State::Indeterminate as i32;
            operation.result.reason = "lifecycle_worker_failed".into();
            state.lifecycle_busy = false;
            state.loaded = None;
            state.capabilities = api::BackendCapabilities::default();
            publish(&self.inner, &mut state);
        }
    }
}
pub(super) fn close_admission(inner: &Inner) {
    if let Ok(mut state) = inner.state.lock() {
        state.loaded = None;
        state.capabilities = api::BackendCapabilities::default();
        publish(inner, &mut state);
    }
}
pub(super) fn refresh_capabilities(inner: &Inner) {
    // Observations must not wait behind a load/acceptance acknowledgement.
    let (capabilities, summary, memory, telemetry) = match inner.backend.try_lock() {
        Ok(backend) => (
            backend.capabilities(),
            backend.prefix_cache_summary(),
            backend.memory_report(),
            backend.telemetry_report(),
        ),
        Err(std::sync::TryLockError::WouldBlock) => return,
        Err(std::sync::TryLockError::Poisoned(_)) => {
            (api::BackendCapabilities::default(), None, None, None)
        }
    };
    if let Ok(mut state) = inner.state.lock() {
        // the summary changes with every request; watchers are told about it only through a snapshot they ask for
        state.prefix_cache_json = summary.unwrap_or_default();
        state.memory_json = memory.unwrap_or_default();
        state.telemetry_json = telemetry.unwrap_or_default();
        let capabilities = if state.loaded.is_some() {
            capabilities
        } else {
            api::BackendCapabilities::default()
        };
        if state.capabilities != capabilities {
            state.capabilities = capabilities;
            publish(inner, &mut state);
        }
    }
}
pub(super) fn cancel_detached(inner: Arc<Inner>, id: String) {
    tokio::task::spawn_blocking(move || {
        if let Ok(mut backend) = inner.backend.lock() {
            let _ = backend.cancel(&id);
        }
    });
}
impl Drop for AcceptanceGuard {
    fn drop(&mut self) {
        if self.armed {
            // The caller lost observation before acceptance was resolved. Keep
            // the request fence and withdraw readiness; cancellation alone is
            // not proof that the device completed or that the slot is reusable.
            close_admission(&self.inner);
            cancel_detached(self.inner.clone(), self.id.clone());
        }
    }
}
pub(super) fn cancel_and_drain(inner: &Arc<Inner>, id: &str, source: &mut api::GenerationStream) {
    if let Ok(mut backend) = inner.backend.lock() {
        let _ = backend.cancel(id);
    }
    // Only a real terminal permits slot reuse. Missing/uncertain completion
    // retains admission closed; no EOF is interpreted as device completion.
    while let Ok(Some(event)) = source.recv() {
        if matches!(event, api::GenerationEvent::Terminal(_)) {
            refresh_capabilities(inner);
            clear_active(inner, id);
            break;
        }
    }
}
/// Releases the generation slot only for a terminal the backend really sent.
/// A synthesized terminal (the backend channel ended without one) gives no
/// completion proof, so the slot stays owned and model admission closes.
pub(super) fn settle(
    inner: &Arc<Inner>,
    id: &str,
    source: &mut api::GenerationStream,
    terminal: bool,
    confirmed: bool,
) {
    if terminal && confirmed {
        refresh_capabilities(inner);
        clear_active(inner, id);
    } else if terminal {
        close_admission(inner);
    } else {
        cancel_and_drain(inner, id, source);
    }
}
impl Stream for GenerationResponse {
    type Item = Result<proto::GenerationFrame, Status>;
    fn poll_next(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let result = Pin::new(&mut self.receiver).poll_next(context);
        if let Poll::Ready(Some(Ok(frame))) = &result
            && matches!(
                frame.payload,
                Some(proto::generation_frame::Payload::Terminal(_))
            )
        {
            self.terminal = true;
        }
        result
    }
}
impl Drop for GenerationResponse {
    fn drop(&mut self) {
        if !self.terminal {
            cancel_detached(self.inner.clone(), self.id.clone());
        }
    }
}
/// A frame of the request's stream.
fn frame_of(
    id: &str,
    epoch: &str,
    sequence: u64,
    payload: proto::generation_frame::Payload,
) -> proto::GenerationFrame {
    proto::GenerationFrame {
        request_id: id.to_owned(),
        epoch: epoch.to_owned(),
        sequence,
        payload: Some(payload),
    }
}
/// The next backend event and whether the backend really sent it; a closed channel yields a synthesized failure.
fn next_event(source: &mut api::GenerationStream) -> (api::GenerationEvent, bool) {
    match source.recv() {
        Ok(Some(event)) => (event, true),
        _ => (
            api::GenerationEvent::Terminal(api::GenerationTerminal::Failed {
                code: api::ErrorCode::Internal,
                message: "missing_terminal".into(),
                retryable: false,
            }),
            false,
        ),
    }
}
/// The terminal that replaces an event whose frame exceeds the frame limit.
fn frame_limit_failure(id: &str, epoch: &str, sequence: u64) -> proto::GenerationFrame {
    let failed = api::GenerationEvent::Terminal(api::GenerationTerminal::Failed {
        code: api::ErrorCode::ResourceExhausted,
        message: "output_frame_limit".into(),
        retryable: false,
    });
    frame_of(id, epoch, sequence, event_to_proto(failed))
}
/// The frame of an event, or the frame-limit failure when the event does not fit; and whether it was replaced.
fn encode_bounded_frame(
    id: &str,
    epoch: &str,
    sequence: u64,
    event: api::GenerationEvent,
) -> (proto::GenerationFrame, bool) {
    let frame = frame_of(id, epoch, sequence, event_to_proto(event));
    if frame.encoded_len() > FRAME_LIMIT {
        (frame_limit_failure(id, epoch, sequence), true)
    } else {
        (frame, false)
    }
}
pub(super) fn pump(
    inner: Arc<Inner>,
    id: String,
    epoch: String,
    mut source: api::GenerationStream,
    sender: mpsc::Sender<Result<proto::GenerationFrame, Status>>,
) {
    let mut sequence = 1;
    let accepted = proto::generation_frame::Payload::Accepted(proto::Accepted { accepted: true });
    if sender
        .blocking_send(Ok(frame_of(&id, &epoch, sequence, accepted)))
        .is_err()
    {
        cancel_and_drain(&inner, &id, &mut source);
        return;
    }
    loop {
        let (event, confirmed) = next_event(&mut source);
        sequence += 1;
        let terminal = matches!(event, api::GenerationEvent::Terminal(_));
        let (outgoing, oversized) = encode_bounded_frame(&id, &epoch, sequence, event);
        let sent = sender.blocking_send(Ok(outgoing)).is_ok();
        if oversized || !sent || terminal {
            settle(&inner, &id, &mut source, terminal, confirmed);
            return;
        }
    }
}

pub(super) fn capabilities_to_proto(value: &api::BackendCapabilities) -> proto::Capabilities {
    proto::Capabilities {
        models: value
            .supported_models
            .iter()
            .map(|m| proto::SupportedModelTuple {
                family: m.family.clone(),
                architecture: m.architecture.clone(),
                weight_format: m.weight_format.clone(),
            })
            .collect(),
        max_concurrent_generations: u32::try_from(value.max_concurrent_generations).unwrap_or(0),
        cancellation: value.supports_cancellation,
        tool_call_streaming: value.supports_tool_call_streaming,
    }
}
pub(super) fn usage_to_proto(value: api::Usage) -> proto::Usage {
    proto::Usage {
        input_tokens: value.input_tokens,
        output_tokens: value.output_tokens,
        reused_input_tokens: value.reused_input_tokens,
    }
}
