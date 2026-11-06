//! The MTP speculative generation loop.
use super::*;
use crate::qwen_forward::mtp_decode::MtpVerifiedWindow;

pub(super) fn generate_mtp<C: Clock>(
    run: Generation<'_, '_, '_, C>,
    prompt: &[u32],
    max: u32,
) -> Result<(FinishReason, Usage), GenerationFailure> {
    generate_mtp_resume(run, prompt, max, None, &mut None)
}

/// The decoder to continue with, the product of the retained prefix, the tokens reused and the committed tokens so far.
type Resumed = (MtpDecoder, Option<TargetStepProduct>, usize, Vec<u32>);

/// A fresh decoder, or the retained one after its prefix was validated against this prompt.
fn begin_decoder<C: Clock>(
    run: &mut Generation<'_, '_, '_, C>,
    prompt: &[u32],
    resume: Option<MtpContinuation>,
) -> Result<Resumed, GenerationFailure> {
    Ok(match resume {
        Some(old) => {
            if !append_compatible(&old.tokens, prompt) {
                return Err(invalid("resident MTP prefix mismatch").into());
            }
            old.decoder
                .validate_resume(run.binding, run.session, &old.product, &old.tokens)
                .map_err(|e| run.mtp_error(e))?;
            let reused = old.tokens.len();
            (old.decoder, Some(old.product), reused, old.tokens)
        }
        None => (
            if run.execution == EvaluationExecution::ExperimentalNativeIntegerIq3Windowed256RetainedGr {
                MtpDecoder::new_kv_prefill(run.binding, run.session, prompt)
            } else {
                MtpDecoder::new(run.binding)
            }
            .map_err(|e| run.mtp_error(e))?,
            None,
            0,
            Vec::new(),
        ),
    })
}

/// Decode one token, push it through the UTF-8 buffer and emit the text it completes.
fn emit_token_text<C: Clock>(
    run: &Generation<'_, '_, '_, C>,
    utf8: &mut Utf8Pending,
    token: u32,
) -> Result<(), GenerationFailure> {
    let bytes = run.tokenizer.decode_bytes(&[token]).map_err(|_| unavailable("MTP token decoding failed"))?;
    if let Some(text) = utf8.push(&bytes)? {
        run.emit(GenerationEvent::TextDelta { text })?;
    }
    Ok(())
}

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
fn adaptive_prefill_on<C: Clock>(run: &Generation<'_, '_, '_, C>) -> bool {
    run.moe_cache.uses_strata_adaptive_experts()
}

#[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
fn adaptive_prefill_on<C: Clock>(_run: &Generation<'_, '_, '_, C>) -> bool {
    false
}

/// The end of the tile that starts at `position`. Keep the last known-next edge and final head in one joint tile.
/// A completed fresh KV warmer cannot admit a second final tile.
fn tile_end<C: Clock>(run: &Generation<'_, '_, '_, C>, span: (usize, usize), adaptive_prefill: bool) -> usize {
    let (position, len) = span;
    let mut end = position.saturating_add(run.prefill_tile_cap()).min(len);
    if adaptive_prefill && len - end == 1 && end - position > 1 {
        end -= 1;
    }
    end
}

/// The prompt's tiles after the retained prefix. Each tile preserves the genuine last-known-next edge. A final tile
/// obtains its actual head product; no intermediate greedy IDs are minted.
fn prefill_tiles<C: Clock>(
    run: &mut Generation<'_, '_, '_, C>,
    prompt: &[u32],
    decoder: &mut MtpDecoder,
    start: Instant,
    state: (usize, &mut Option<TargetStepProduct>, &mut Vec<u32>),
) -> Result<(), GenerationFailure> {
    let (reused, latest, committed) = state;
    let adaptive_prefill = adaptive_prefill_on(run);
    let mut position = reused;
    while position < prompt.len() {
        if run.clock.since(start) > GENERATION_TIMEOUT {
            return Err(unavailable("generation deadline exceeded").into());
        }
        let end = tile_end(run, (position, prompt.len()), adaptive_prefill);
        let next = prompt.get(end).copied();
        let lone = end - position == 1 && next.is_none() && !adaptive_prefill;
        let product = if lone {
            // Other policies keep the original lone-row actual-head producer.
            Some(run.target_step(prompt[position], position)?)
        } else {
            run.prefill_chunk(&prompt[position..end], position, next, decoder, start)?
        };
        keep_final_product(latest, product, next.is_none())?;
        committed.extend_from_slice(&prompt[position..end]);
        position = end;
    }
    Ok(())
}

/// Only the final tile yields a head product; an intermediate one must not.
fn keep_final_product(
    latest: &mut Option<TargetStepProduct>,
    product: Option<TargetStepProduct>,
    is_final: bool,
) -> Result<(), GenerationFailure> {
    if is_final {
        *latest = Some(product.ok_or_else(|| invalid("missing final prefill source"))?);
    } else if product.is_some() {
        return Err(invalid("unexpected intermediate prefill head").into());
    }
    Ok(())
}

/// The verified window from `product`: the cancel probe also watches the shutdown flag, the sink and the deadline.
fn verified_window<C: Clock>(
    run: &mut Generation<'_, '_, '_, C>,
    decoder: &mut MtpDecoder,
    product: TargetStepProduct,
    spec: MtpWindowSpec,
    start: Instant,
) -> Result<MtpVerifiedWindow, GenerationFailure> {
    let cancel = run.cancel;
    let shared = run.shared;
    let sink = run.sink;
    decoder
        .window(
            run.binding,
            product,
            run.session,
            run.output,
            run.kar_cache.as_deref_mut(),
            run.moe_cache,
            run.dense_cache,
            spec,
            || {
                cancel.load(Ordering::Acquire)
                    || shared.shutdown.load(Ordering::Acquire)
                    || sink.is_closed()
                    || run.clock.since(start) > GENERATION_TIMEOUT
            },
        )
        .map_err(|e| window_failure(run, e, start))
}

fn window_failure<C: Clock>(run: &Generation<'_, '_, '_, C>, e: MtpWindowError, start: Instant) -> GenerationFailure {
    match e {
        MtpWindowError::Cancelled if run.clock.since(start) > GENERATION_TIMEOUT => {
            GenerationFailure::Backend(unavailable("generation deadline exceeded"))
        }
        MtpWindowError::Cancelled => GenerationFailure::Cancelled,
        MtpWindowError::Forward(error) => run.mtp_error(error),
    }
}

fn observe_window<C: Clock>(run: &Generation<'_, '_, '_, C>, draft_steps: usize, tokens: &[TokenId], stopped: bool) {
    run.observe(|r| {
        let mut ids = [0; 4];
        if tokens.len() <= ids.len() {
            for (slot, token) in ids.iter_mut().zip(tokens) {
                *slot = token.get();
            }
            r.window(draft_steps, &ids[..tokens.len()], stopped);
        } else {
            r.window(draft_steps, &[u32::MAX; 5], stopped);
        }
    });
}

/// Commit and emit the tokens of a verified window; returns the product to continue from and whether the window
/// stopped.
fn commit_window<C: Clock>(
    run: &Generation<'_, '_, '_, C>,
    window: MtpVerifiedWindow,
    utf8: &mut Utf8Pending,
    progress: (&mut Vec<u32>, &mut u64),
) -> Result<(TargetStepProduct, bool), GenerationFailure> {
    let (committed, count) = progress;
    {
        use std::io::Write;
        let _ = writeln!(
            std::io::stderr().lock(),
            "leleka-mtp phase=verified-window draft_steps={} accepted={}",
            window.draft_steps(),
            window.tokens().len()
        );
    }
    let draft_steps = window.draft_steps();
    let (tokens, next, stopped) = window.into_parts();
    observe_window(run, draft_steps, &tokens, stopped);
    if tokens.is_empty() && !stopped {
        return Err(run.mtp_error(crate::qwen_forward::contract::Error::IdentityMismatch));
    }
    for token in tokens {
        run.observe(|r| r.token(token.get()));
        committed.push(token.get());
        emit_token_text(run, utf8, token.get())?;
        *count += 1;
    }
    Ok((next, stopped))
}

pub(super) fn generate_mtp_resume<C: Clock>(
    mut run: Generation<'_, '_, '_, C>,
    prompt: &[u32],
    max: u32,
    resume: Option<MtpContinuation>,
    publish: &mut Option<MtpContinuation>,
) -> Result<(FinishReason, Usage), GenerationFailure> {
    *publish = None;
    let start = run.clock.now();
    let (mut decoder, mut latest, reused, mut committed) = begin_decoder(&mut run, prompt, resume)?;
    run.observe(|r| r.retained(reused));
    let vocabulary = Dimension::new(248320).map_err(|e| run.mtp_error(e))?;
    let eos = TokenId::new(u64::from(run.eos), vocabulary).map_err(|e| run.mtp_error(e))?;
    let capacity = prompt
        .len()
        .checked_add(max as usize)
        .filter(|n| *n <= run.context_tokens as usize)
        .ok_or_else(|| exhausted("resident MTP prefix exceeds context"))?;
    committed
        .try_reserve(capacity.saturating_sub(committed.len()))
        .map_err(|_| exhausted("resident MTP prefix allocation failed"))?;
    // The retained draft ends immediately before the retained last target
    // cell. Its known-next edge must be warmed before advancing that target.
    if let Some(&next) = prompt.get(reused)
        && let Some(product) = latest.as_ref()
    {
        if run.cancelled() {
            return Err(GenerationFailure::Cancelled);
        }
        let next = TokenId::new(u64::from(next), vocabulary).map_err(|e| run.mtp_error(e))?;
        decoder.warm_retained(run.binding, run.session, product, next, run.moe_cache).map_err(|e| run.mtp_error(e))?;
    }
    prefill_tiles(&mut run, prompt, &mut decoder, start, (reused, &mut latest, &mut committed))?;
    let mut product = latest.ok_or_else(|| invalid("empty MTP prompt"))?;
    if reused == 0 && run.execution == EvaluationExecution::ExperimentalNativeIntegerIq3Windowed256RetainedGr {
        decoder.finish_kv_prefill(run.binding, run.session, &product, &committed).map_err(|e| run.mtp_error(e))?;
    }
    run.observe(|r| r.prefilled());
    let mut utf8 = Utf8Pending::default();
    let mut count = 0_u64;
    let reason = loop {
        if run.clock.since(start) > GENERATION_TIMEOUT {
            return Err(unavailable("generation deadline exceeded").into());
        }
        if run.cancelled() {
            return Err(GenerationFailure::Cancelled);
        }
        if count == u64::from(max) {
            break FinishReason::Length;
        }
        let authoritative = product.predicted(run.session).map_err(|e| run.mtp_error(e))?;
        if authoritative == eos {
            run.observe(|r| r.token(eos.get()));
            count += 1;
            break FinishReason::Stop;
        }
        if count + 1 == u64::from(max) {
            run.observe(|r| r.token(authoritative.get()));
            // The last public token is already authoritative. As in Native,
            // no draft or unused next-position target step runs at max output.
            emit_token_text(&run, &mut utf8, authoritative.get())?;
            count += 1;
            break FinishReason::Length;
        }
        // Bound the target advances by the operator's context, independently
        // of the verified model's larger Position dimension.
        let position = prompt.len().checked_add(count as usize).ok_or_else(|| exhausted("MTP context exhausted"))?;
        let _ = native_position(run.binding.input_constants(), run.context_tokens, position)?;
        let remaining = (max as usize - count as usize - 1).min(run.context_tokens as usize - position);
        let spec = MtpWindowSpec::new(4, remaining, Some(eos)).map_err(|e| run.mtp_error(e))?;
        let window = verified_window(&mut run, &mut decoder, product, spec, start)?;
        let (next, stopped) = commit_window(&run, window, &mut utf8, (&mut committed, &mut count))?;
        product = next;
        if count == u64::from(max) {
            break FinishReason::Length;
        }
        if stopped {
            run.observe(|r| r.token(eos.get()));
            count += 1; // Authoritative EOS, as in the ordinary mode.
            break FinishReason::Stop;
        }
    };
    if matches!(reason, FinishReason::Length) {
        utf8.finish_length(|text| run.emit(GenerationEvent::TextDelta { text }))?;
    } else {
        utf8.finish()?;
    }
    let usage = Usage { input_tokens: prompt.len() as u64, output_tokens: count, reused_input_tokens: reused as u64 };
    run.emit(GenerationEvent::Usage(usage.clone()))?;
    decoder.validate_resume(run.binding, run.session, &product, &committed).map_err(|e| run.mtp_error(e))?;
    if run.cancelled() {
        return Err(GenerationFailure::Cancelled);
    }
    run.observe(|r| r.decoded());
    *publish = Some(MtpContinuation { decoder, product, tokens: committed });
    Ok((reason, usage))
}
