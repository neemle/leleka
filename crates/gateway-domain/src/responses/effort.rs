//! What the request asks of the model's reasoning, and which sampler fields a model family cannot carry.

use crate::codec::TextCodec;
use crate::responses::request::{CreateRequest, TextFormat};
use leleka_gateway_text::prompt::Effort;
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

/// The first sampler the request sets that the gpt-oss worker's `GEN` line cannot carry.
pub fn unsupported_gptoss_sampling(
    sampling: &leleka_sampler_ref::RequestSampling,
) -> Option<&'static str> {
    if sampling.top_k.is_some() {
        Some("top_k")
    } else if sampling.min_p.is_some() {
        Some("min_p")
    } else if sampling.repetition_penalty.is_some_and(|v| v != 1.0) {
        Some("repetition_penalty")
    } else if sampling.frequency_penalty.is_some_and(|v| v != 0.0) {
        Some("frequency_penalty")
    } else if sampling.presence_penalty.is_some_and(|v| v != 0.0) {
        Some("presence_penalty")
    } else {
        None
    }
}

pub fn is_structured(request: &CreateRequest) -> bool {
    request
        .text
        .as_ref()
        .is_some_and(|text| !matches!(text.format, TextFormat::Text))
}
