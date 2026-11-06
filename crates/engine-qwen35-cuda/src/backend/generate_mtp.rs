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

/// The vocabulary of the MTP head and the EOS token of the request in it.
fn mtp_vocabulary<C: Clock>(run: &Generation<'_, '_, '_, C>) -> Result<(Dimension, TokenId), GenerationFailure> {
    let vocabulary = Dimension::new(248320).map_err(|e| run.mtp_error(e))?;
    let eos = TokenId::new(u64::from(run.eos), vocabulary).map_err(|e| run.mtp_error(e))?;
    Ok((vocabulary, eos))
}

/// The committed tokens are reserved for the whole request up front, inside the operator's context.
fn reserve_committed<C: Clock>(
    run: &Generation<'_, '_, '_, C>,
    sizes: (usize, u32),
    committed: &mut Vec<u32>,
) -> Result<(), GenerationFailure> {
    let (prompt_len, max) = sizes;
    let capacity = prompt_len
        .checked_add(max as usize)
        .filter(|n| *n <= run.context_tokens as usize)
        .ok_or_else(|| exhausted("resident MTP prefix exceeds context"))?;
    committed
        .try_reserve(capacity.saturating_sub(committed.len()))
        .map_err(|_| exhausted("resident MTP prefix allocation failed"))?;
    Ok(())
}

/// The retained draft ends immediately before the retained last target cell. Its known-next edge must be warmed before
/// advancing that target.
fn warm_retained_edge<C: Clock>(
    run: &mut Generation<'_, '_, '_, C>,
    prompt: &[u32],
    retained: (usize, Option<&TargetStepProduct>),
    decoder: &mut MtpDecoder,
) -> Result<(), GenerationFailure> {
    let (reused, latest) = retained;
    let (Some(&next), Some(product)) = (prompt.get(reused), latest) else { return Ok(()) };
    if run.cancelled() {
        return Err(GenerationFailure::Cancelled);
    }
    let (vocabulary, _) = mtp_vocabulary(run)?;
    let next = TokenId::new(u64::from(next), vocabulary).map_err(|e| run.mtp_error(e))?;
    decoder.warm_retained(run.binding, run.session, product, next, run.moe_cache).map_err(|e| run.mtp_error(e))
}

/// What one iteration of the decode loop decided.
enum Step {
    Next(TargetStepProduct),
    Done(FinishReason, TargetStepProduct),
}

/// The decode loop's mutable state besides the product.
struct Decoding {
    decoder: MtpDecoder,
    committed: Vec<u32>,
    utf8: Utf8Pending,
    count: u64,
}

/// The fixed facts of the decode loop.
struct Limits {
    prompt_len: usize,
    max: u32,
    eos: TokenId,
    start: Instant,
}

fn deadline_or_cancel<C: Clock>(run: &Generation<'_, '_, '_, C>, start: Instant) -> Result<(), GenerationFailure> {
    if run.clock.since(start) > GENERATION_TIMEOUT {
        return Err(unavailable("generation deadline exceeded").into());
    }
    if run.cancelled() {
        return Err(GenerationFailure::Cancelled);
    }
    Ok(())
}

/// Bound the target advances by the operator's context, independently of the verified model's larger Position dimension.
fn window_spec<C: Clock>(
    run: &Generation<'_, '_, '_, C>,
    lim: &Limits,
    count: u64,
) -> Result<MtpWindowSpec, GenerationFailure> {
    let position = lim.prompt_len.checked_add(count as usize).ok_or_else(|| exhausted("MTP context exhausted"))?;
    let _ = native_position(run.binding.input_constants(), run.context_tokens, position)?;
    let remaining = (lim.max as usize - count as usize - 1).min(run.context_tokens as usize - position);
    Ok(MtpWindowSpec::new(4, remaining, Some(lim.eos)).map_err(|e| run.mtp_error(e))?)
}

/// The authoritative token ends the request when it is the EOS or the last one the budget allows: it is counted and
/// (but for the EOS) emitted. The last public token is already authoritative. As in Native, no draft or unused
/// next-position target step runs at max output.
fn terminal_token<C: Clock>(
    run: &Generation<'_, '_, '_, C>,
    d: &mut Decoding,
    lim: &Limits,
    authoritative: TokenId,
) -> Result<Option<FinishReason>, GenerationFailure> {
    let stop = authoritative == lim.eos;
    if !stop && d.count + 1 != u64::from(lim.max) {
        return Ok(None);
    }
    run.observe(|r| r.token(authoritative.get()));
    if !stop {
        emit_token_text(run, &mut d.utf8, authoritative.get())?;
    }
    d.count += 1;
    Ok(Some(if stop { FinishReason::Stop } else { FinishReason::Length }))
}

/// One round of the loop: the authoritative token of `product`, or a verified window from it.
fn step<C: Clock>(
    run: &mut Generation<'_, '_, '_, C>,
    d: &mut Decoding,
    lim: &Limits,
    product: TargetStepProduct,
) -> Result<Step, GenerationFailure> {
    deadline_or_cancel(run, lim.start)?;
    if d.count == u64::from(lim.max) {
        return Ok(Step::Done(FinishReason::Length, product));
    }
    let authoritative = product.predicted(run.session).map_err(|e| run.mtp_error(e))?;
    if let Some(reason) = terminal_token(run, d, lim, authoritative)? {
        return Ok(Step::Done(reason, product));
    }
    let spec = window_spec(run, lim, d.count)?;
    let window = verified_window(run, &mut d.decoder, product, spec, lim.start)?;
    let (next, stopped) = commit_window(run, window, &mut d.utf8, (&mut d.committed, &mut d.count))?;
    Ok(after_window(run, d, lim, (next, stopped)))
}

/// After a committed window: the budget may be spent, or the window may have ended on the EOS.
fn after_window<C: Clock>(
    run: &Generation<'_, '_, '_, C>,
    d: &mut Decoding,
    lim: &Limits,
    window: (TargetStepProduct, bool),
) -> Step {
    let (next, stopped) = window;
    if d.count == u64::from(lim.max) {
        return Step::Done(FinishReason::Length, next);
    }
    if stopped {
        run.observe(|r| r.token(lim.eos.get()));
        d.count += 1; // Authoritative EOS, as in the ordinary mode.
        return Step::Done(FinishReason::Stop, next);
    }
    Step::Next(next)
}

/// The decoder with the whole prompt read: resumed or fresh, its retained edge warmed, the prompt tiles run and the
/// KV prefill finished. Returns the loop's state, the product to decode from and the number of reused tokens.
fn open_decode<C: Clock>(
    run: &mut Generation<'_, '_, '_, C>,
    prompt: &[u32],
    request: (u32, Option<MtpContinuation>),
    start: Instant,
) -> Result<(Decoding, TargetStepProduct, usize), GenerationFailure> {
    let (max, resume) = request;
    let (mut decoder, mut latest, reused, mut committed) = begin_decoder(run, prompt, resume)?;
    run.observe(|r| r.retained(reused));
    mtp_vocabulary(run)?;
    reserve_committed(run, (prompt.len(), max), &mut committed)?;
    warm_retained_edge(run, prompt, (reused, latest.as_ref()), &mut decoder)?;
    prefill_tiles(run, prompt, &mut decoder, start, (reused, &mut latest, &mut committed))?;
    let product = latest.ok_or_else(|| invalid("empty MTP prompt"))?;
    if reused == 0 && run.execution == EvaluationExecution::ExperimentalNativeIntegerIq3Windowed256RetainedGr {
        decoder.finish_kv_prefill(run.binding, run.session, &product, &committed).map_err(|e| run.mtp_error(e))?;
    }
    run.observe(|r| r.prefilled());
    Ok((Decoding { decoder, committed, utf8: Utf8Pending::default(), count: 0 }, product, reused))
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
    let (mut d, mut product, reused) = open_decode(&mut run, prompt, (max, resume), start)?;
    let lim = Limits { prompt_len: prompt.len(), max, eos: mtp_vocabulary(&run)?.1, start };
    let reason = loop {
        match step(&mut run, &mut d, &lim, product)? {
            Step::Next(next) => product = next,
            Step::Done(reason, last) => {
                product = last;
                break reason;
            }
        }
    };
    let usage = finish_stream(&run, &mut d, &reason, (prompt.len(), reused))?;
    d.decoder.validate_resume(run.binding, run.session, &product, &d.committed).map_err(|e| run.mtp_error(e))?;
    if run.cancelled() {
        return Err(GenerationFailure::Cancelled);
    }
    run.observe(|r| r.decoded());
    *publish = Some(MtpContinuation { decoder: d.decoder, product, tokens: d.committed });
    Ok((reason, usage))
}

/// The stream's last text and the usage event.
fn finish_stream<C: Clock>(
    run: &Generation<'_, '_, '_, C>,
    d: &mut Decoding,
    reason: &FinishReason,
    lens: (usize, usize),
) -> Result<Usage, GenerationFailure> {
    if matches!(reason, FinishReason::Length) {
        d.utf8.finish_length(|text| run.emit(GenerationEvent::TextDelta { text }))?;
    } else {
        d.utf8.finish()?;
    }
    let usage = Usage { input_tokens: lens.0 as u64, output_tokens: d.count, reused_input_tokens: lens.1 as u64 };
    run.emit(GenerationEvent::Usage(usage.clone()))?;
    Ok(usage)
}
