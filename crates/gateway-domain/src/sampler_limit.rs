//! The samplers of a request that the worker of some models cannot carry, and what the gateway does about them.

use crate::responses::request::CreateRequest;
use leleka_sampler_ref::RequestSampling;

/// A sampler of a request that the worker of some models cannot carry.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Sampler {
    TopK,
    MinP,
    RepetitionPenalty,
    FrequencyPenalty,
    PresencePenalty,
}

impl Sampler {
    /// The name of the request field, as an error names it.
    pub fn param(self) -> &'static str {
        match self {
            Self::TopK => "top_k",
            Self::MinP => "min_p",
            Self::RepetitionPenalty => "repetition_penalty",
            Self::FrequencyPenalty => "frequency_penalty",
            Self::PresencePenalty => "presence_penalty",
        }
    }
}

/// What a model's worker cannot sample: the samplers, in the order they are checked, and the words of the error a
/// client gets for asking for one of them.
#[derive(Clone, Copy, Debug)]
pub struct SamplingLimit {
    pub unsupported: &'static [Sampler],
    pub message: &'static str,
}

/// Whether the request sets the sampler to something other than its neutral value.
fn is_set(sampler: Sampler, sampling: &RequestSampling) -> bool {
    match sampler {
        Sampler::TopK => sampling.top_k.is_some(),
        Sampler::MinP => sampling.min_p.is_some(),
        Sampler::RepetitionPenalty => sampling.repetition_penalty.is_some_and(|v| v != 1.0),
        Sampler::FrequencyPenalty => sampling.frequency_penalty.is_some_and(|v| v != 0.0),
        Sampler::PresencePenalty => sampling.presence_penalty.is_some_and(|v| v != 0.0),
    }
}

/// The first sampler the request sets that the model's worker cannot carry.
pub fn unsupported_sampler(
    sampling: &RequestSampling,
    limit: &SamplingLimit,
) -> Option<&'static str> {
    let set = limit
        .unsupported
        .iter()
        .find(|sampler| is_set(**sampler, sampling));
    set.map(|sampler| sampler.param())
}

/// Remove the samplers the model's worker cannot carry from the request (the server defaults must not reach it).
pub fn drop_unsupported_samplers(request: &mut CreateRequest, limit: &SamplingLimit) {
    for sampler in limit.unsupported {
        match sampler {
            Sampler::TopK => request.top_k = None,
            Sampler::MinP => request.min_p = None,
            Sampler::RepetitionPenalty => {
                request.repetition_penalty = None;
                request.penalty_last_n = None;
            }
            Sampler::FrequencyPenalty => request.frequency_penalty = None,
            Sampler::PresencePenalty => request.presence_penalty = None,
        }
    }
}

#[cfg(test)]
mod tests;
