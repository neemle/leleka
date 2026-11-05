//! The MTP speculative generation loop.
use super::*;

pub(super) fn generate_mtp<C: Clock>(
    run: Generation<'_, '_, '_, C>,
    prompt: &[u32],
    max: u32,
) -> Result<(FinishReason, Usage), GenerationFailure> {
    generate_mtp_resume(run, prompt, max, None, &mut None)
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
    let (mut decoder, mut latest, reused, mut committed) = match resume {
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
            if run.execution
                == EvaluationExecution::ExperimentalNativeIntegerIq3Windowed256RetainedGr
            {
                MtpDecoder::new_kv_prefill(run.binding, run.session, prompt)
            } else {
                MtpDecoder::new(run.binding)
            }
            .map_err(|e| run.mtp_error(e))?,
            None,
            0,
            Vec::new(),
        ),
    };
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
        decoder
            .warm_retained(run.binding, run.session, product, next, run.moe_cache)
            .map_err(|e| run.mtp_error(e))?;
    }
    // Each tile preserves the genuine last-known-next edge. A final tile
    // obtains its actual head product; no intermediate greedy IDs are minted.
    #[cfg(all(
        any(target_os = "linux", target_os = "windows"),
        target_arch = "x86_64"
    ))]
    let adaptive_prefill = run.moe_cache.uses_strata_adaptive_experts();
    #[cfg(not(all(
        any(target_os = "linux", target_os = "windows"),
        target_arch = "x86_64"
    )))]
    let adaptive_prefill = false;
    let mut position = reused;
    while position < prompt.len() {
        if run.clock.since(start) > GENERATION_TIMEOUT {
            return Err(unavailable("generation deadline exceeded").into());
        }
        let mut end = position
            .saturating_add(run.prefill_tile_cap())
            .min(prompt.len());
        // Keep the last known-next edge and final head in one joint tile.
        // A completed fresh KV warmer cannot admit a second final tile.
        if adaptive_prefill && prompt.len() - end == 1 && end - position > 1 {
            end -= 1;
        }
        let next = prompt.get(end).copied();
        let product = if end - position == 1 && next.is_none() && !adaptive_prefill {
            // Other policies keep the original lone-row actual-head producer.
            Some(run.target_step(prompt[position], position)?)
        } else {
            run.prefill_chunk(&prompt[position..end], position, next, &mut decoder, start)?
        };
        if next.is_none() {
            latest = Some(product.ok_or_else(|| invalid("missing final prefill source"))?);
        } else if product.is_some() {
            return Err(invalid("unexpected intermediate prefill head").into());
        }
        committed.extend_from_slice(&prompt[position..end]);
        position = end;
    }
    let mut product = latest.ok_or_else(|| invalid("empty MTP prompt"))?;
    if reused == 0
        && run.execution == EvaluationExecution::ExperimentalNativeIntegerIq3Windowed256RetainedGr
    {
        decoder
            .finish_kv_prefill(run.binding, run.session, &product, &committed)
            .map_err(|e| run.mtp_error(e))?;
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
        let authoritative = product
            .predicted(run.session)
            .map_err(|e| run.mtp_error(e))?;
        if authoritative == eos {
            run.observe(|r| r.token(eos.get()));
            count += 1;
            break FinishReason::Stop;
        }
        if count + 1 == u64::from(max) {
            run.observe(|r| r.token(authoritative.get()));
            // The last public token is already authoritative. As in Native,
            // no draft or unused next-position target step runs at max output.
            let bytes = run
                .tokenizer
                .decode_bytes(&[authoritative.get()])
                .map_err(|_| unavailable("MTP token decoding failed"))?;
            if let Some(text) = utf8.push(&bytes)? {
                run.emit(GenerationEvent::TextDelta { text })?;
            }
            count += 1;
            break FinishReason::Length;
        }
        // Bound the target advances by the operator's context, independently
        // of the verified model's larger Position dimension.
        let position = prompt
            .len()
            .checked_add(count as usize)
            .ok_or_else(|| exhausted("MTP context exhausted"))?;
        let _ = native_position(run.binding.input_constants(), run.context_tokens, position)?;
        let remaining =
            (max as usize - count as usize - 1).min(run.context_tokens as usize - position);
        let spec = MtpWindowSpec::new(4, remaining, Some(eos)).map_err(|e| run.mtp_error(e))?;
        let cancel = run.cancel;
        let shared = run.shared;
        let sink = run.sink;
        let window = decoder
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
            .map_err(|e| match e {
                MtpWindowError::Cancelled if run.clock.since(start) > GENERATION_TIMEOUT => {
                    GenerationFailure::Backend(unavailable("generation deadline exceeded"))
                }
                MtpWindowError::Cancelled => GenerationFailure::Cancelled,
                MtpWindowError::Forward(error) => run.mtp_error(error),
            })?;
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
        run.observe(|r| {
            let mut ids = [0; 4];
            if tokens.len() <= ids.len() {
                for (slot, token) in ids.iter_mut().zip(&tokens) {
                    *slot = token.get();
                }
                r.window(draft_steps, &ids[..tokens.len()], stopped);
            } else {
                r.window(draft_steps, &[u32::MAX; 5], stopped);
            }
        });
        if tokens.is_empty() && !stopped {
            return Err(run.mtp_error(crate::qwen_forward::contract::Error::IdentityMismatch));
        }
        for token in tokens {
            run.observe(|r| r.token(token.get()));
            committed.push(token.get());
            let bytes = run
                .tokenizer
                .decode_bytes(&[token.get()])
                .map_err(|_| unavailable("MTP token decoding failed"))?;
            if let Some(text) = utf8.push(&bytes)? {
                run.emit(GenerationEvent::TextDelta { text })?;
            }
            count += 1;
        }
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
    let usage = Usage {
        input_tokens: prompt.len() as u64,
        output_tokens: count,
        reused_input_tokens: reused as u64,
    };
    run.emit(GenerationEvent::Usage(usage.clone()))?;
    decoder
        .validate_resume(run.binding, run.session, &product, &committed)
        .map_err(|e| run.mtp_error(e))?;
    if run.cancelled() {
        return Err(GenerationFailure::Cancelled);
    }
    run.observe(|r| r.decoded());
    *publish = Some(MtpContinuation {
        decoder,
        product,
        tokens: committed,
    });
    Ok((reason, usage))
}
