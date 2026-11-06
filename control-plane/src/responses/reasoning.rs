//! The reasoning stream splitter (`</think>` across chunks) and the reasoning-budget plan of a request.

#[allow(unused_imports)]
use super::*;

#[derive(Default)]
pub(super) struct ReasoningStream {
    pending: Vec<u8>,
    pub(super) ended: bool,
}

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

/// The prompt text, for tests and callers that do not read pictures.
#[cfg(test)]
pub(super) fn render_request_prompt(request: &CreateRequest) -> Result<String, String> {
    render_request(request, &tests::test_marks()).map(|(prompt, _)| prompt)
}
