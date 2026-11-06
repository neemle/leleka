//! Moved out of the parent module by STRA-338: fn generate.

#[allow(unused_imports)]
use super::*;
use crate::qwen_forward::original_serve_engine::ServeOutcome;
use crate::qwen_forward::original_serve_residency::ResidencyStats;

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
    let sampler = request_sampler(request, clock_seed()).map_err(|_| invalid("unsupported generation request"))?;
    let serve_request = ServeRequest::new(
        prompt.iter().map(|&t| t as i32).collect(),
        request.max_output_tokens as usize,
        sampler.as_ref(),
        clock_seed(),
        spec_min_p,
        crate::qwen_forward::original_serve_request::original_stop_tokens(eos),
    );
    let stop_tokens = crate::qwen_forward::original_serve_request::original_stop_tokens(eos);
    let cancelled = || cancel.load(Ordering::Acquire) || shared.shutdown.load(Ordering::Acquire) || sink.is_closed();
    let start = clock.now();
    let mut utf8 = Utf8Pending::default();
    let mut count: u64 = 0;
    let mut captured: Option<GenerationFailure> = None;
    let mut timed_out = false;
    let mut generated_ids: Vec<i32> = Vec::new();
    leleka_memory::telemetry::request_started_at(prompt.len() as u64, start);
    let result = {
        let mut emit = |tokens: &[i32]| -> Result<(), ForwardError> {
            generated_ids.extend_from_slice(tokens);
            leleka_memory::telemetry::tokens_delivered_at(tokens.len() as u64, clock.now());
            let mut deliver = |token: i32| -> Result<(), GenerationFailure> {
                count += 1;
                if stop_tokens.contains(&token) {
                    // the authoritative EOS (<|im_end|> or <|endoftext|>) counts as an output token and carries no text
                    return Ok(());
                }
                let bytes =
                    tokenizer.decode_bytes(&[token as u32]).map_err(|_| unavailable("native token decoding failed"))?;
                if let Some(text) = utf8.push(&bytes)? {
                    emit_event(sink, &cancelled, clock, GenerationEvent::TextDelta { text })?;
                }
                Ok(())
            };
            for &token in tokens {
                if let Err(failure) = deliver(token) {
                    captured = Some(failure);
                    return Err(ForwardError::InputRead);
                }
            }
            Ok(())
        };
        let mut cancel_probe = || {
            if clock.since(start) > GENERATION_TIMEOUT {
                timed_out = true;
                return true;
            }
            cancelled()
        };
        stack.serve(&serve_request, &mut emit, &mut cancel_probe)
    };
    let outcome = served_outcome(captured.take(), timed_out, result)?;
    if let Some(directory) = crate::settings::process().serve.capture_dir.as_ref() {
        capture_request(
            std::path::Path::new(directory),
            prompt,
            &generated_ids,
            request,
            outcome.rounds as u64,
            stack.reused_tokens() as u64,
        );
    }
    let reason = match outcome.stop {
        ServeStop::Eos => FinishReason::Stop,
        ServeStop::Length | ServeStop::Context => FinishReason::Length,
    };
    if matches!(reason, FinishReason::Length) {
        utf8.finish_length(|text| emit_event(sink, &cancelled, clock, GenerationEvent::TextDelta { text }))?;
    } else {
        utf8.finish()?;
    }
    let usage = Usage {
        input_tokens: prompt.len() as u64,
        output_tokens: count,
        reused_input_tokens: stack.reused_tokens() as u64,
    };
    report_completed(&*stack, sink, &cancelled, clock, request, &usage, outcome)?;
    if cancelled() {
        return Err(GenerationFailure::Cancelled);
    }
    Ok((reason, usage))
}

/// The serve call's result as the request's outcome: a failure captured while delivering, the deadline, or the stack's own refusal.
fn served_outcome(
    captured: Option<GenerationFailure>,
    timed_out: bool,
    result: Result<ServeOutcome, ServeError>,
) -> Result<ServeOutcome, GenerationFailure> {
    if let Some(failure) = captured {
        leleka_memory::telemetry::request_aborted();
        return Err(failure);
    }
    if timed_out {
        leleka_memory::telemetry::request_aborted();
        return Err(unavailable("generation deadline exceeded").into());
    }
    match result {
        Ok(outcome) => Ok(outcome),
        Err(ServeError::Cancelled) => {
            leleka_memory::telemetry::request_aborted();
            Err(GenerationFailure::Cancelled)
        }
        Err(ServeError::Refused(admission)) => {
            leleka_memory::telemetry::request_aborted();
            Err(admission_error(admission).into())
        }
        Err(ServeError::Failed(error)) => {
            leleka_memory::telemetry::request_aborted();
            operator_class("leleka-serve request failed", error);
            Err(unavailable("Original serve request failed").into())
        }
        Err(ServeError::Broken(error)) => {
            leleka_memory::telemetry::request_aborted();
            operator_class("leleka-serve stack lost an owner", error);
            Err(unavailable("Original serve stack lost a physical owner").into())
        }
    }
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
