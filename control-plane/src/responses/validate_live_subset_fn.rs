//! Moved out of the parent module by STRA-338: fn validate_live_subset, fn api_error, impl ResponseTrace.

#[allow(unused_imports)]
use super::*;

pub(super) fn validate_live_subset(
    request: &CreateRequest,
) -> Result<(), (&'static str, &'static str)> {
    if request.tool_choice.as_ref().is_some_and(|choice| {
        choice != "auto"
            && choice != "none"
            && choice != "required"
            && choice["type"] != "function"
            && choice["type"] != "custom"
            && choice["type"] != "allowed_tools"
    }) {
        return Err((
            "tool_choice",
            "only auto, none, required, allowed_tools and forced top-level function/custom choices are connected",
        ));
    }
    if request
        .truncation
        .as_deref()
        .is_some_and(|value| value != "disabled")
    {
        return Err(("truncation", "automatic truncation is not connected yet"));
    }
    Ok(())
}

pub(super) fn api_error(
    status: StatusCode,
    kind: &'static str,
    code: &'static str,
    param: Option<&'static str>,
    message: &str,
) -> Response {
    (
        status,
        Json(json!({"error": {"message": message, "type": kind, "param": param, "code": code}})),
    )
        .into_response()
}

impl ResponseTrace {
    pub fn build(
        request: &CreateRequest,
        items: &[OutputItem],
        usage: Usage,
        id: &str,
        created_at: u64,
        completed_at: u64,
    ) -> Result<Self, String> {
        Self::build_with_terminal(request, items, usage, id, created_at, completed_at, false)
    }
}
