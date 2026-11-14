//! The reasoning-budget plan of a request.

use super::{AppState, Arc, CreateRequest, SharedCodec, reasoning_enabled};
#[cfg(test)]
use super::{render_request, tests};

/// The reasoning-budget wrap-up for this request, if thinking is on and a budget is set (the
/// request's `reasoning_budget_tokens`, else the config's).
pub(super) fn reasoning_plan(
    request: &CreateRequest,
    state: &AppState,
    codec: &SharedCodec,
) -> Option<crate::wire::ReasoningPlan> {
    // The wrap-up and the byte accounting are the Qwen path's; the Harmony family has no reasoning budget.
    let tokenizer = codec.qwen()?;
    if !reasoning_enabled(request, codec.as_ref()) {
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
