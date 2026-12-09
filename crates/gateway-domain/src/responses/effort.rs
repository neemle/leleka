//! What the request asks of the model's reasoning, and which sampler fields a model family cannot carry.

use crate::codec::TextCodec;
use crate::responses::request::{CreateRequest, TextFormat};
use leleka_gateway_text::prompt::Effort;
use serde_json::Value;

pub fn reasoning_effort(request: &CreateRequest) -> Result<Effort, (&'static str, &'static str)> {
    Ok(requested_effort(request)?.unwrap_or(Effort::XHigh))
}

pub(crate) fn requested_effort(
    request: &CreateRequest,
) -> Result<Option<Effort>, (&'static str, &'static str)> {
    let Some(value) = &request.reasoning else {
        return Ok(None);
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

fn effort_level(effort: Option<&Value>) -> Result<Option<Effort>, (&'static str, &'static str)> {
    match effort {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(effort)) => match effort.as_str() {
            "none" | "off" => Ok(Some(Effort::None)),
            // The template has no "minimal"; the closest instruction it has is the brief one.
            "minimal" | "low" => Ok(Some(Effort::Low)),
            "medium" => Ok(Some(Effort::Medium)),
            "high" => Ok(Some(Effort::High)),
            "xhigh" | "max" => Ok(Some(Effort::XHigh)),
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

pub fn is_structured(request: &CreateRequest) -> bool {
    request
        .text
        .as_ref()
        .is_some_and(|text| !matches!(text.format, TextFormat::Text))
}
