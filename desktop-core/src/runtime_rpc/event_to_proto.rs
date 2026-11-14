//! Conversion of backend generation events (text, tool-call deltas, usage, terminal and its error code) into the
//! protobuf payload of a generation frame sent to the gateway.

use super::{api, proto, usage_to_proto};

pub(super) fn event_to_proto(value: api::GenerationEvent) -> proto::generation_frame::Payload {
    use proto::generation_frame::Payload;
    match value {
        api::GenerationEvent::TextDelta { text } => Payload::Text(proto::TextDelta { text }),
        api::GenerationEvent::ToolCallDelta {
            index,
            id,
            name,
            arguments_delta,
        } => Payload::Tool(proto::ToolCallDelta {
            index,
            id,
            name,
            arguments_delta,
        }),
        api::GenerationEvent::Usage(usage) => Payload::Usage(usage_to_proto(usage)),
        api::GenerationEvent::Terminal(terminal) => Payload::Terminal(terminal_to_proto(terminal)),
    }
}

/// The wire terminal: state 1 completed, 2 failed, 3 cancelled.
fn terminal_to_proto(terminal: api::GenerationTerminal) -> proto::Terminal {
    match terminal {
        api::GenerationTerminal::Completed { reason, usage } => proto::Terminal {
            state: 1,
            reason: match reason {
                api::FinishReason::Stop => "stop",
                api::FinishReason::Length => "length",
                api::FinishReason::ToolCalls => "tool_calls",
            }
            .into(),
            usage: Some(usage_to_proto(usage)),
            error_code: String::new(),
            retryable: false,
        },
        api::GenerationTerminal::Cancelled => proto::Terminal {
            state: 3,
            reason: "cancelled".into(),
            usage: None,
            error_code: String::new(),
            retryable: false,
        },
        api::GenerationTerminal::Failed { code, .. } => proto::Terminal {
            state: 2,
            reason: "generation_failed".into(),
            usage: None,
            error_code: error_code_name(code).into(),
            retryable: false,
        },
    }
}

fn error_code_name(code: api::ErrorCode) -> &'static str {
    match code {
        api::ErrorCode::InvalidRequest => "invalid_request",
        api::ErrorCode::UnsupportedModel => "unsupported_model",
        api::ErrorCode::ResourceExhausted => "resource_exhausted",
        api::ErrorCode::BackendUnavailable => "backend_unavailable",
        api::ErrorCode::Internal => "internal",
    }
}
