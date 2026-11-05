//! Moved out of the parent module by STRA-338: impl ReasoningStream, fn unsupported_gptoss_sampling, fn reasoning_plan, fn is_structured, fn render_request_prompt, impl Owned ....

#[allow(unused_imports)]
use super::*;

impl ReasoningStream {
    pub(super) fn push(&mut self, bytes: &[u8]) -> String {
        if self.ended {
            return String::new();
        }
        self.pending.extend_from_slice(bytes);
        let marker = b"</think>";
        if let Some(at) = self
            .pending
            .windows(marker.len())
            .position(|part| part == marker)
        {
            let text = String::from_utf8_lossy(&self.pending[..at]).into_owned();
            self.pending.clear();
            self.ended = true;
            return text;
        }
        let keep = (1..marker.len())
            .rev()
            .find(|n| self.pending.ends_with(&marker[..*n]))
            .unwrap_or(0);
        let tail = self.pending.split_off(self.pending.len() - keep);
        let text = drain_utf8(&mut self.pending, false);
        self.pending.extend_from_slice(&tail);
        text
    }

    pub(super) fn finish(&mut self) -> String {
        drain_utf8(&mut self.pending, true)
    }
}

/// The first sampler the request sets that the gpt-oss worker's `GEN` line cannot carry.
pub(super) fn unsupported_gptoss_sampling(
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

/// The reasoning-budget wrap-up for this request, if thinking is on and a budget is set (the
/// request's `reasoning_budget_tokens`, else the config's).
pub(super) fn reasoning_plan(
    request: &CreateRequest,
    state: &AppState,
    codec: &Arc<dyn TextCodec>,
) -> Option<crate::wire::ReasoningPlan> {
    // The wrap-up and the byte accounting are the Qwen path's; the Harmony family has no reasoning budget.
    let tokenizer = codec.qwen()?;
    if !reasoning_enabled(request, codec.family()) {
        return None;
    }
    let budget = leleka_serving_policy::reasoning::parse_budget(
        request.reasoning_budget_tokens.as_ref(),
        state.services.settings.reasoning_budget_default(),
    )
    .ok()??;
    let wrap_up = tokenizer
        .encode(leleka_serving_policy::reasoning::WRAP_UP, true)
        .ok()?;
    let stop_ids = ["<|im_end|>", "<|endoftext|>"]
        .into_iter()
        .filter_map(|name| tokenizer.special_id(name))
        .collect();
    let bytes_of = tokenizer.clone();
    Some(crate::wire::ReasoningPlan {
        budget,
        wrap_up,
        stop_ids,
        token_bytes: Arc::new(move |id| bytes_of.decode_bytes(&[id]).unwrap_or_default()),
    })
}

pub(super) fn is_structured(request: &CreateRequest) -> bool {
    request
        .text
        .as_ref()
        .is_some_and(|text| !matches!(text.format, TextFormat::Text))
}

/// The prompt text, for tests and callers that do not read pictures.
#[cfg(test)]
pub(super) fn render_request_prompt(request: &CreateRequest) -> Result<String, String> {
    render_request(request, &tests::test_marks()).map(|(prompt, _)| prompt)
}

impl Owned {
    pub(super) fn new(role: Role, content: String, reasoning: Option<String>) -> Self {
        Self {
            role,
            content,
            reasoning,
            parts: None,
        }
    }
}

/// Every string of a JSON value (keys too) through [`LiteralMarks::mark`]: a tool's description and parameter schema.
pub(super) fn mark_json(marks: &LiteralMarks, value: &Value) -> Value {
    match value {
        Value::String(text) => Value::String(marks.mark(text).into_owned()),
        Value::Array(items) => {
            Value::Array(items.iter().map(|item| mark_json(marks, item)).collect())
        }
        Value::Object(fields) => Value::Object(
            fields
                .iter()
                .map(|(key, item)| (marks.mark(key).into_owned(), mark_json(marks, item)))
                .collect(),
        ),
        other => other.clone(),
    }
}
