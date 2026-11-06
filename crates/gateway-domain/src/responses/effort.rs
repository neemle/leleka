//! What the request asks of the model's reasoning, and which sampler fields a model family cannot carry.

use crate::codec::{Sampler, SamplingLimit, TextCodec};
use crate::responses::request::{CreateRequest, TextFormat};
use leleka_gateway_text::prompt::Effort;
use leleka_sampler_ref::RequestSampling;
use serde_json::Value;

pub fn reasoning_effort(request: &CreateRequest) -> Result<Effort, (&'static str, &'static str)> {
    let Some(value) = &request.reasoning else {
        return Ok(Effort::XHigh);
    };
    let fields = value
        .as_object()
        .ok_or(("reasoning", "reasoning must be an object"))?;
    check_reasoning_fields(fields)?;
    effort_level(fields.get("effort"))
}

fn check_reasoning_fields(
    fields: &serde_json::Map<String, Value>,
) -> Result<(), (&'static str, &'static str)> {
    if fields
        .keys()
        .any(|key| !matches!(key.as_str(), "effort" | "summary"))
    {
        return Err(("reasoning", "only effort and summary are supported"));
    }
    if fields
        .get("summary")
        .is_some_and(|value| !value.is_null() && value != "auto" && value != "none")
    {
        return Err((
            "reasoning.summary",
            "only auto, none or null is supported; this runtime returns raw reasoning content with an empty summary",
        ));
    }
    Ok(())
}

fn effort_level(effort: Option<&Value>) -> Result<Effort, (&'static str, &'static str)> {
    match effort {
        None | Some(Value::Null) => Ok(Effort::XHigh),
        Some(Value::String(effort)) => match effort.as_str() {
            "none" => Ok(Effort::None),
            // The template has no "minimal"; the closest instruction it has is the brief one.
            "minimal" | "low" => Ok(Effort::Low),
            "medium" => Ok(Effort::Medium),
            "high" => Ok(Effort::High),
            "xhigh" => Ok(Effort::XHigh),
            _ => Err((
                "reasoning.effort",
                "use none, minimal, low, medium, high or xhigh",
            )),
        },
        _ => Err(("reasoning.effort", "effort must be a string or null")),
    }
}

/// Whether the output starts inside a reasoning block that ends with `</think>`. A model that always reasons does.
pub fn reasoning_enabled<C: TextCodec + ?Sized>(request: &CreateRequest, codec: &C) -> bool {
    codec.always_reasons() || reasoning_effort(request).is_ok_and(|effort| effort != Effort::None)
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

pub fn is_structured(request: &CreateRequest) -> bool {
    request
        .text
        .as_ref()
        .is_some_and(|text| !matches!(text.format, TextFormat::Text))
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIMIT: SamplingLimit = SamplingLimit {
        unsupported: &[
            Sampler::TopK,
            Sampler::RepetitionPenalty,
            Sampler::PresencePenalty,
        ],
        message: "limited",
    };

    #[test]
    fn the_first_unsupported_sampler_that_is_set_is_named() {
        let neutral = RequestSampling {
            repetition_penalty: Some(1.0),
            presence_penalty: Some(0.0),
            min_p: Some(0.1),
            ..Default::default()
        };
        assert_eq!(unsupported_sampler(&neutral, &LIMIT), None);
        let set = RequestSampling {
            presence_penalty: Some(0.5),
            repetition_penalty: Some(1.1),
            ..neutral
        };
        assert_eq!(
            unsupported_sampler(&set, &LIMIT),
            Some("repetition_penalty")
        );
    }

    #[test]
    fn the_unsupported_samplers_leave_the_request() {
        let mut request: CreateRequest = serde_json::from_value(
            serde_json::json!({"model": "m", "input": "x", "top_k": 5, "min_p": 0.1, "repetition_penalty": 1.2,
                "penalty_last_n": 64, "frequency_penalty": 0.3}),
        )
        .unwrap();
        drop_unsupported_samplers(&mut request, &LIMIT);
        assert_eq!(request.top_k, None);
        assert_eq!(request.repetition_penalty, None);
        assert_eq!(request.penalty_last_n, None);
        assert_eq!(request.min_p, Some(0.1));
        assert_eq!(request.frequency_penalty, Some(0.3));
    }
}
