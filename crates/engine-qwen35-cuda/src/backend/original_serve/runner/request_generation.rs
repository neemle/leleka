//! One request over the Original serve stack: the token delivery to the client, the stop signals and the final
//! usage, telemetry and operator lines.

use super::{
    AtomicBool, CapturedIds, Clock, FinishReason, ForwardError, GENERATION_TIMEOUT, GenerationEvent, GenerationFailure,
    GenerationRequest, GenerationSink, Ordering, PhaseDurations, ServeDevice, ServeError, ServeRequest, ServeStop,
    Shared, Tokenizer, Usage, Utf8Pending, admission_error, capture_request, clock_seed, emit_event, invalid,
    log_request_end, request_sampler, tier_shares_since_previous, unavailable,
};
use crate::qwen_forward::original_serve_engine::ServeOutcome;
use crate::qwen_forward::original_serve_request::RequestSampling;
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
    fn new(link: &ClientLink<'x, C>, vocabulary: &TokenVocabulary<'x>, cancelled: &'x F) -> Self {
        let stop_tokens = crate::qwen_forward::original_serve_request::original_stop_tokens(vocabulary.eos);
        let (tokenizer, sink, clock) = (vocabulary.tokenizer, link.sink, link.clock);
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
fn serve_request_for(to_serve: RequestToServe<'_>, eos: u32) -> Result<ServeRequest, GenerationFailure> {
    let RequestToServe { request, prompt, spec_min_p, settings, .. } = to_serve;
    let sampler = request_sampler(request, clock_seed()).map_err(|_| invalid("unsupported generation request"))?;
    Ok(ServeRequest::new(
        prompt.iter().map(|&t| t as i32).collect(),
        request.max_output_tokens as usize,
        RequestSampling {
            plan: sampler.as_ref(),
            entropy: clock_seed(),
            path: crate::qwen_forward::original_serve_config::sampler_path_in(settings),
        },
        spec_min_p,
        crate::qwen_forward::original_serve_request::original_stop_tokens(eos),
    ))
}

/// The client side of one request: the stream it reads, the signals that stop the request and the request clock.
pub(in super::super::super) struct ClientLink<'x, C: Clock> {
    pub(in super::super::super) sink: &'x GenerationSink,
    pub(in super::super::super) cancel: &'x AtomicBool,
    pub(in super::super::super) shared: &'x Shared,
    pub(in super::super::super) clock: &'x C,
}

impl<C: Clock> ClientLink<'_, C> {
    /// Whether the request must stop: it was cancelled, the backend shuts down or the client closed the stream.
    fn should_stop(&self) -> bool {
        self.cancel.load(Ordering::Acquire) || self.shared.shutdown.load(Ordering::Acquire) || self.sink.is_closed()
    }
}

/// How token ids become text and which id ends a reply.
pub(in super::super::super) struct TokenVocabulary<'x> {
    pub(in super::super::super) tokenizer: &'x Tokenizer,
    pub(in super::super::super) eos: u32,
}

/// The request as the engine must serve it: the client's request, its prompt ids and the speculative `min_p` floor.
#[derive(Clone, Copy)]
pub(in super::super::super) struct RequestToServe<'x> {
    pub(in super::super::super) request: &'x GenerationRequest,
    pub(in super::super::super) prompt: &'x [u32],
    pub(in super::super::super) spec_min_p: f32,
    /// The operator settings: the sampling kernel and the capture directory of the request.
    pub(in super::super::super) settings: &'x crate::settings::Settings,
    /// The expert tier's counters after the previous request of this owner loop, to turn the stack-lifetime figures
    /// into this request's share.
    pub(in super::super::super) previous_tier: &'x std::cell::RefCell<Option<leleka_memory::telemetry::TierCounters>>,
}

/// One request over the stack; the caller owns the stream/terminal bookkeeping.
pub(in super::super::super) fn generate<C: Clock>(
    stack: &mut impl ServeDevice,
    link: &ClientLink<'_, C>,
    vocabulary: &TokenVocabulary<'_>,
    to_serve: RequestToServe<'_>,
) -> Result<(FinishReason, Usage), GenerationFailure> {
    let RequestToServe { request, prompt, .. } = to_serve;
    let clock = link.clock;
    let serve_request = serve_request_for(to_serve, vocabulary.eos)?;
    let cancelled = || link.should_stop();
    let start = clock.now();
    let mut delivery = Delivery::new(link, vocabulary, &cancelled);
    leleka_memory::telemetry::request_started_at(prompt.len() as u64, start);
    let mut timed_out = false;
    let mut probe = || {
        timed_out = timed_out || clock.since(start) > GENERATION_TIMEOUT;
        timed_out || cancelled()
    };
    let result = stack.serve(&serve_request, &mut |tokens: &[i32]| delivery.deliver(tokens), &mut probe);
    let outcome = served_outcome(delivery.captured.take(), timed_out, result)?;
    finish_request(stack, link, to_serve, (delivery, outcome))
}

/// The request is written out for the offline replay when the operator named a capture directory.
fn capture_if_configured(
    stack: &impl ServeDevice,
    ids: (&[u32], &[i32]),
    request: &GenerationRequest,
    (outcome, capture_dir): (ServeOutcome, Option<&std::ffi::OsStr>),
) {
    if let Some(directory) = capture_dir {
        let (prompt, generated) = ids;
        let reused = stack.reused_tokens() as u64;
        let ids = CapturedIds { prompt, generated };
        capture_request(std::path::Path::new(directory), ids, request, outcome.rounds as u64, reused);
    }
}

/// The stream's last text, the usage, the telemetry and the operator lines of a request that was served.
fn finish_request<F: Fn() -> bool, C: Clock>(
    stack: &impl ServeDevice,
    link: &ClientLink<'_, C>,
    asked: RequestToServe<'_>,
    served: (Delivery<'_, F, C>, ServeOutcome),
) -> Result<(FinishReason, Usage), GenerationFailure> {
    let RequestToServe { request, prompt, settings, previous_tier, .. } = asked;
    let (mut delivery, outcome) = served;
    let (sink, clock) = (link.sink, link.clock);
    let capture_dir = settings.serve.capture_dir.as_deref();
    capture_if_configured(stack, (prompt, &delivery.generated_ids), request, (outcome, capture_dir));
    let reason = match outcome.stop {
        ServeStop::Eos => FinishReason::Stop,
        ServeStop::Length | ServeStop::Context => FinishReason::Length,
    };
    let cancelled = delivery.cancelled;
    if matches!(reason, FinishReason::Length) {
        delivery.utf8.finish_length(|text| emit_event(sink, cancelled, clock, GenerationEvent::TextDelta { text }))?;
    } else {
        delivery.utf8.finish()?;
    }
    let reused_input_tokens = stack.reused_tokens() as u64;
    let usage = Usage { input_tokens: prompt.len() as u64, output_tokens: delivery.count, reused_input_tokens };
    report_completed(stack, &delivery, (request, previous_tier), &usage, outcome)?;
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
fn report_completed<F: Fn() -> bool, C: Clock>(
    stack: &impl ServeDevice,
    delivery: &Delivery<'_, F, C>,
    (request, previous_tier): (&GenerationRequest, &std::cell::RefCell<Option<leleka_memory::telemetry::TierCounters>>),
    usage: &Usage,
    outcome: ServeOutcome,
) -> Result<(), GenerationFailure> {
    let (sink, cancelled, clock) = (delivery.sink, delivery.cancelled, delivery.clock);
    let (prompt_ms, decode_ms) = stack.last_timing();
    let tier_stats = stack.expert_tier_stats();
    let tier = record_request_telemetry(request, usage, (prompt_ms, decode_ms), (outcome, tier_stats));
    emit_event(sink, cancelled, clock, GenerationEvent::Usage(usage.clone()))?;
    let shares = tier.map(|now| tier_shares_since_previous(previous_tier, now));
    log_request_end(&request.request_id, usage, PhaseDurations { prefill_ms: prompt_ms, decode_ms }, outcome, shares);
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
