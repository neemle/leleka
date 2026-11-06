//! Moved out of the parent module by STRA-338: fn generate.

#[allow(unused_imports)]
use super::*;
use crate::qwen_forward::original_serve_engine::ServeOutcome;
use crate::qwen_forward::original_serve_residency::ResidencyStats;

/// The tokens of a request on their way to the client: decoded, buffered to whole UTF-8 characters and emitted.
struct Delivery<'x, F: Fn() -> bool, C: Clock> {
    tokenizer: &'x Tokenizer,
    sink: &'x GenerationSink,
    cancelled: &'x F,
    clock: &'x C,
    stop_tokens: Vec<i32>,
    utf8: Utf8Pending,
    count: u64,
    captured: Option<GenerationFailure>,
    generated_ids: Vec<i32>,
}

impl<'x, F: Fn() -> bool, C: Clock> Delivery<'x, F, C> {
    fn new(io: &RequestIo<'x, C>, cancelled: &'x F) -> Self {
        let stop_tokens = crate::qwen_forward::original_serve_request::original_stop_tokens(io.eos);
        let (tokenizer, sink, clock) = (io.tokenizer, io.sink, io.clock);
        let utf8 = Utf8Pending::default();
        Self {
            tokenizer,
            sink,
            cancelled,
            clock,
            stop_tokens,
            utf8,
            count: 0,
            captured: None,
            generated_ids: Vec::new(),
        }
    }

    /// The authoritative EOS (<|im_end|> or <|endoftext|>) counts as an output token and carries no text.
    fn deliver_one(&mut self, token: i32) -> Result<(), GenerationFailure> {
        self.count += 1;
        if self.stop_tokens.contains(&token) {
            return Ok(());
        }
        let bytes =
            self.tokenizer.decode_bytes(&[token as u32]).map_err(|_| unavailable("native token decoding failed"))?;
        if let Some(text) = self.utf8.push(&bytes)? {
            emit_event(self.sink, self.cancelled, self.clock, GenerationEvent::TextDelta { text })?;
        }
        Ok(())
    }

    /// One round's committed tokens; a delivery failure is kept and ends the serve call.
    fn deliver(&mut self, tokens: &[i32]) -> Result<(), ForwardError> {
        self.generated_ids.extend_from_slice(tokens);
        leleka_memory::telemetry::tokens_delivered_at(tokens.len() as u64, self.clock.now());
        for &token in tokens {
            if let Err(failure) = self.deliver_one(token) {
                self.captured = Some(failure);
                return Err(ForwardError::InputRead);
            }
        }
        Ok(())
    }
}

/// The request as the stack serves it: the prompt, the budget, the sampler and the stop tokens.
fn serve_request_for(
    request: &GenerationRequest,
    prompt: &[u32],
    eos: u32,
    spec_min_p: f32,
) -> Result<ServeRequest, GenerationFailure> {
    let sampler = request_sampler(request, clock_seed()).map_err(|_| invalid("unsupported generation request"))?;
    Ok(ServeRequest::new(
        prompt.iter().map(|&t| t as i32).collect(),
        request.max_output_tokens as usize,
        sampler.as_ref(),
        clock_seed(),
        spec_min_p,
        crate::qwen_forward::original_serve_request::original_stop_tokens(eos),
    ))
}

/// What one request reads besides the stack: the tokenizer, the stream, the stop flags and the clock.
struct RequestIo<'x, C: Clock> {
    tokenizer: &'x Tokenizer,
    sink: &'x GenerationSink,
    cancel: &'x AtomicBool,
    shared: &'x Shared,
    eos: u32,
    spec_min_p: f32,
    clock: &'x C,
}

/// One request over the stack; the caller owns the stream/terminal bookkeeping.
#[allow(clippy::too_many_arguments)]
pub(in super::super::super) fn generate(
    stack: &mut impl ServeDevice,
    tokenizer: &Tokenizer,
    sink: &GenerationSink,
    cancel: &AtomicBool,
    shared: &Shared,
    eos: u32,
    prompt: &[u32],
    request: &GenerationRequest,
    spec_min_p: f32,
    clock: &impl Clock,
) -> Result<(FinishReason, Usage), GenerationFailure> {
    let io = RequestIo { tokenizer, sink, cancel, shared, eos, spec_min_p, clock };
    generate_with(stack, &io, prompt, request)
}

fn generate_with<C: Clock>(
    stack: &mut impl ServeDevice,
    io: &RequestIo<'_, C>,
    prompt: &[u32],
    request: &GenerationRequest,
) -> Result<(FinishReason, Usage), GenerationFailure> {
    let (sink, cancel, shared, clock) = (io.sink, io.cancel, io.shared, io.clock);
    let serve_request = serve_request_for(request, prompt, io.eos, io.spec_min_p)?;
    let cancelled = || cancel.load(Ordering::Acquire) || shared.shutdown.load(Ordering::Acquire) || sink.is_closed();
    let start = clock.now();
    let mut delivery = Delivery::new(io, &cancelled);
    leleka_memory::telemetry::request_started_at(prompt.len() as u64, start);
    let mut timed_out = false;
    let mut probe = || {
        timed_out = timed_out || clock.since(start) > GENERATION_TIMEOUT;
        timed_out || cancelled()
    };
    let result = stack.serve(&serve_request, &mut |tokens: &[i32]| delivery.deliver(tokens), &mut probe);
    let outcome = served_outcome(delivery.captured.take(), timed_out, result)?;
    finish_request(stack, (io, (sink, cancel)), (prompt, request), (delivery, outcome))
}

/// `LELEKA_CAPTURE_DIR`: the request is written out for the offline replay.
fn capture_if_configured(
    stack: &impl ServeDevice,
    ids: (&[u32], &[i32]),
    request: &GenerationRequest,
    outcome: ServeOutcome,
) {
    if let Some(directory) = crate::settings::process().serve.capture_dir.as_ref() {
        let (prompt, generated) = ids;
        let reused = stack.reused_tokens() as u64;
        capture_request(std::path::Path::new(directory), prompt, generated, request, outcome.rounds as u64, reused);
    }
}

/// The stream's last text, the usage, the telemetry and the operator lines of a request that was served.
fn finish_request<F: Fn() -> bool, C: Clock>(
    stack: &impl ServeDevice,
    io: (&RequestIo<'_, C>, (&GenerationSink, &AtomicBool)),
    asked: (&[u32], &GenerationRequest),
    served: (Delivery<'_, F, C>, ServeOutcome),
) -> Result<(FinishReason, Usage), GenerationFailure> {
    let ((env, (sink, _)), (prompt, request), (mut delivery, outcome)) = (io, asked, served);
    capture_if_configured(stack, (prompt, &delivery.generated_ids), request, outcome);
    let reason = match outcome.stop {
        ServeStop::Eos => FinishReason::Stop,
        ServeStop::Length | ServeStop::Context => FinishReason::Length,
    };
    let cancelled = delivery.cancelled;
    if matches!(reason, FinishReason::Length) {
        delivery
            .utf8
            .finish_length(|text| emit_event(sink, cancelled, env.clock, GenerationEvent::TextDelta { text }))?;
    } else {
        delivery.utf8.finish()?;
    }
    let reused_input_tokens = stack.reused_tokens() as u64;
    let usage = Usage { input_tokens: prompt.len() as u64, output_tokens: delivery.count, reused_input_tokens };
    report_completed(stack, sink, cancelled, env.clock, request, &usage, outcome)?;
    if cancelled() {
        return Err(GenerationFailure::Cancelled);
    }
    Ok((reason, usage))
}

/// The serve call's result as the request's outcome: a failure captured while delivering, the deadline, or the stack's
/// own refusal.
fn served_outcome(
    captured: Option<GenerationFailure>,
    timed_out: bool,
    result: Result<ServeOutcome, ServeError>,
) -> Result<ServeOutcome, GenerationFailure> {
    if captured.is_some() || timed_out {
        leleka_memory::telemetry::request_aborted();
        return Err(captured.unwrap_or_else(|| unavailable("generation deadline exceeded").into()));
    }
    let error = match result {
        Ok(outcome) => return Ok(outcome),
        Err(error) => error,
    };
    leleka_memory::telemetry::request_aborted();
    Err(match error {
        ServeError::Cancelled => GenerationFailure::Cancelled,
        ServeError::Refused(admission) => admission_error(admission).into(),
        ServeError::Failed(error) => {
            operator_class("leleka-serve request failed", error);
            unavailable("Original serve request failed").into()
        }
        ServeError::Broken(error) => {
            operator_class("leleka-serve stack lost an owner", error);
            unavailable("Original serve stack lost a physical owner").into()
        }
    })
}

fn operator_class(what: &str, class: impl std::fmt::Debug) {
    use std::io::Write;
    let _ = writeln!(std::io::stderr().lock(), "{what}: class={class:?}");
}

/// The telemetry, the usage event and the operator lines of a request that completed.
fn report_completed(
    stack: &impl ServeDevice,
    sink: &GenerationSink,
    cancelled: &impl Fn() -> bool,
    clock: &impl Clock,
    request: &GenerationRequest,
    usage: &Usage,
    outcome: ServeOutcome,
) -> Result<(), GenerationFailure> {
    let (prompt_ms, decode_ms) = stack.last_timing();
    let tier_stats = stack.expert_tier_stats();
    let tier = record_request_telemetry(request, usage, (prompt_ms, decode_ms), (outcome, tier_stats));
    emit_event(sink, cancelled, clock, GenerationEvent::Usage(usage.clone()))?;
    log_request_end(
        &request.request_id,
        usage,
        prompt_ms,
        decode_ms,
        outcome.produced as u64,
        outcome.rounds as u64,
        tier,
    );
    log_legacy_outcome(stack.reused_tokens(), outcome, tier_stats);
    Ok(())
}

/// The request's telemetry: usage and timings, then the round count and the expert tier's share of it.
fn record_request_telemetry(
    request: &GenerationRequest,
    usage: &Usage,
    timing: (f64, f64),
    served: (ServeOutcome, Option<ResidencyStats>),
) -> Option<leleka_memory::telemetry::TierCounters> {
    let (prompt_ms, decode_ms) = timing;
    let (outcome, tier_stats) = served;
    leleka_memory::telemetry::request_finished(
        usage.input_tokens,
        usage.reused_input_tokens,
        usage.output_tokens,
        prompt_ms,
        decode_ms,
    );
    let tier = tier_stats.map(|s| leleka_memory::telemetry::TierCounters {
        groups: s.groups,
        vram_entries: s.vram_entries,
        pcie_entries: s.pcie_entries,
        cpu_entries: s.cpu_entries,
        adaptations: s.adaptations,
        swaps: s.swaps,
    });
    leleka_memory::telemetry::request_detail(&request.request_id, outcome.rounds as u64, tier);
    tier
}

/// The exact lines scripts/e2e/analyze_session.py parses.
fn log_legacy_outcome(reused: usize, outcome: ServeOutcome, tier_stats: Option<ResidencyStats>) {
    if leleka_obs::settings().legacy {
        leleka_obs::legacy_line(&format!(
            "leleka-serve request outcome=completed produced={} rounds={} reused={reused}",
            outcome.produced, outcome.rounds
        ));
        if let Some(stats) = tier_stats {
            leleka_obs::legacy_line(&format!("leleka-serve {}", stats.describe()));
        }
    }
}
