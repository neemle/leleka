//! Request preparation: sampler plan, prompt tokens, positions.
use super::{BackendError, GenerationRequest, Tokenizer, exhausted, invalid, validate_request};
#[cfg(feature = "preview-path")]
use super::{Dimension, InputConstants, Position};

pub(super) fn request_sampler(
    request: &GenerationRequest,
    entropy: u64,
) -> Result<Option<leleka_sampler_ref::SamplerParams>, leleka_sampler_ref::SamplingError> {
    let s = &request.sampling;
    let raw = leleka_sampler_ref::RequestSampling::from_fixed_point(&leleka_sampler_ref::FixedPoint {
        temperature_milli: request.temperature_milli,
        top_p_micro: s.top_p_micro,
        top_k: s.top_k,
        min_p_micro: s.min_p_micro,
        repetition_penalty_micro: s.repetition_penalty_micro,
        frequency_penalty_micro: s.frequency_penalty_micro,
        presence_penalty_micro: s.presence_penalty_micro,
        penalty_last_n: s.penalty_last_n,
        seed: s.seed,
    });
    let params = leleka_sampler_ref::SamplingParams::resolve(&raw)?;
    Ok(params.needs_sampler().then(|| params.to_sampler_params(entropy)))
}

/// The steady-clock tick the Original takes as the seed of a request without one.
pub(super) fn clock_seed() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |d| d.as_nanos() as u64).max(1)
}
pub(super) fn prepare_prompt(
    tokenizer: &Tokenizer,
    request: &GenerationRequest,
    context: u32,
) -> Result<Vec<u32>, BackendError> {
    validate_request(request)?;
    // The prompt may carry marks (`LiteralMarks`) for control-token text that was inside a message: that text is
    // encoded as ordinary text, the template's own literals as special tokens. A prompt without marks encodes as
    // before.
    let tokens = tokenizer.encode_marked(&request.prompt).map_err(|_| invalid("prompt tokenization failed"))?;
    if tokens.is_empty()
        || tokens.len().checked_add(request.max_output_tokens as usize).is_none_or(|total| total > context as usize)
    {
        return Err(exhausted("prompt and output exceed configured context"));
    }
    Ok(tokens)
}

/// The operator ceiling governs admission, while the opaque Position carries
/// the verified model dimension used by every stage's identity validation.
#[cfg(feature = "preview-path")]
pub(super) fn native_position(
    constants: &InputConstants,
    configured: u32,
    value: usize,
) -> Result<Position, BackendError> {
    let model_context = constants.serving_context_cells();
    if configured == 0 || configured > model_context {
        return Err(invalid("native context configuration invalid"));
    }
    let value = u64::try_from(value).map_err(|_| exhausted("native context exhausted"))?;
    if value >= u64::from(configured) {
        return Err(exhausted("native configured context exhausted"));
    }
    let bound = Dimension::new(u64::from(model_context)).map_err(|_| invalid("verified native context invalid"))?;
    Position::new(value, bound).map_err(|_| exhausted("native model context exhausted"))
}
