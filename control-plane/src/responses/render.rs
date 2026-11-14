//! The prompt of a request. The rendering is `leleka-gateway-domain`; this crate adds the `render_template` stage span.

use super::{CreateRequest, LiteralMarks, render_request_with};
#[cfg(test)]
use super::{Effort, Map, Message, Role};

/// The rendered prompt and the sources of its pictures, in prompt order; see
/// [`leleka_gateway_domain::responses::render_request_with`] for how control-token text is kept literal.
pub(super) fn render_request(
    request: &CreateRequest,
    marks: &LiteralMarks,
) -> Result<(String, Vec<String>), String> {
    render_request_with(request, marks, || {
        crate::stage_trace::span("render_template")
    })
}
