//! The steps the MTP generate loop repeats: start the decoder, prefill the prompt tile by tile, then run, observe and
//! commit each verified window. Kept apart from `generate_mtp` so that loop reads as a sequence of these steps.

use super::{
    Clock, EvaluationExecution, GENERATION_TIMEOUT, Generation, GenerationEvent, GenerationFailure, MtpContinuation,
    Ordering, PrefillTile, Utf8Pending, append_compatible, invalid, unavailable,
};
#[cfg(feature = "preview-path")]
use super::{Instant, MtpDecoder, MtpWindowError, MtpWindowSpec, TargetStepProduct, TokenId};
use crate::qwen_forward::mtp_decode::{MtpVerifiedWindow, MtpWindowRequest, WindowOwners};

/// The decoder to continue with, the product of the retained prefix, the tokens reused and the committed tokens so far.
pub(super) type Resumed = (MtpDecoder, Option<TargetStepProduct>, usize, Vec<u32>);

/// A fresh decoder, or the retained one after its prefix was validated against this prompt.
pub(super) fn begin_decoder<C: Clock>(
    run: &mut Generation<'_, '_, '_, C>,
    prompt: &[u32],
    resume: Option<MtpContinuation>,
) -> Result<Resumed, GenerationFailure> {
    Ok(match resume {
        Some(old) => {
            if !append_compatible(run.binding.input_constants().bound_cells(), &old.tokens, prompt) {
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
pub(super) fn emit_token_text<C: Clock>(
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
pub(super) fn adaptive_prefill_on<C: Clock>(run: &Generation<'_, '_, '_, C>) -> bool {
    run.moe_cache.uses_strata_adaptive_experts()
}

#[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
pub(super) fn adaptive_prefill_on<C: Clock>(_run: &Generation<'_, '_, '_, C>) -> bool {
    false
}

/// The end of the tile that starts at `position`. Keep the last known-next edge and final head in one joint tile.
/// A completed fresh KV warmer cannot admit a second final tile.
pub(super) fn tile_end<C: Clock>(
    run: &Generation<'_, '_, '_, C>,
    span: (usize, usize),
    adaptive_prefill: bool,
) -> usize {
    let (position, len) = span;
    let mut end = position.saturating_add(run.prefill_tile_cap()).min(len);
    if adaptive_prefill && len - end == 1 && end - position > 1 {
        end -= 1;
    }
    end
}

/// The prompt's tiles after the retained prefix. Each tile preserves the genuine last-known-next edge. A final tile
/// obtains its actual head product; no intermediate greedy IDs are minted.
pub(super) fn prefill_tiles<C: Clock>(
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
            let tile = PrefillTile { tokens: &prompt[position..end], position, known_next: next };
            run.prefill_chunk(tile, decoder, start)?
        };
        keep_final_product(latest, product, next.is_none())?;
        committed.extend_from_slice(&prompt[position..end]);
        position = end;
    }
    Ok(())
}

/// Only the final tile yields a head product; an intermediate one must not.
pub(super) fn keep_final_product(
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
pub(super) fn verified_window<C: Clock>(
    run: &mut Generation<'_, '_, '_, C>,
    decoder: &mut MtpDecoder,
    product: TargetStepProduct,
    spec: MtpWindowSpec,
    start: Instant,
) -> Result<MtpVerifiedWindow, GenerationFailure> {
    let cancel = run.cancel;
    let shared = run.shared;
    let sink = run.sink;
    let request = MtpWindowRequest { binding: run.binding, source: product, spec };
    let owners = WindowOwners {
        target: run.session,
        output: run.output,
        kar_cache: run.kar_cache.as_deref_mut(),
        cache: run.moe_cache,
        dense_cache: run.dense_cache,
    };
    decoder
        .window(request, owners, || {
            cancel.load(Ordering::Acquire)
                || shared.shutdown.load(Ordering::Acquire)
                || sink.is_closed()
                || run.clock.since(start) > GENERATION_TIMEOUT
        })
        .map_err(|e| window_failure(run, e, start))
}

pub(super) fn window_failure<C: Clock>(
    run: &Generation<'_, '_, '_, C>,
    e: MtpWindowError,
    start: Instant,
) -> GenerationFailure {
    match e {
        MtpWindowError::Cancelled if run.clock.since(start) > GENERATION_TIMEOUT => {
            GenerationFailure::Backend(unavailable("generation deadline exceeded"))
        }
        MtpWindowError::Cancelled => GenerationFailure::Cancelled,
        MtpWindowError::Forward(error) => run.mtp_error(error),
    }
}

pub(super) fn observe_window<C: Clock>(
    run: &Generation<'_, '_, '_, C>,
    draft_steps: usize,
    tokens: &[TokenId],
    stopped: bool,
) {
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
pub(super) fn commit_window<C: Clock>(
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
