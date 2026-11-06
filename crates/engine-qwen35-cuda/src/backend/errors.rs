//! Constructors of the fixed `BackendError` refusals.
use super::*;

pub(super) fn error(code: ErrorCode, message: &'static str) -> BackendError {
    BackendError {
        code,
        message: message.into(),
        retryable: false,
    }
}
pub(super) fn invalid(message: &'static str) -> BackendError {
    error(ErrorCode::InvalidRequest, message)
}
pub(super) fn invalid_dynamic(message: String) -> BackendError {
    BackendError {
        code: ErrorCode::InvalidRequest,
        message,
        retryable: false,
    }
}
pub(super) fn unsupported_dynamic(message: String) -> BackendError {
    BackendError {
        code: ErrorCode::UnsupportedModel,
        message,
        retryable: false,
    }
}
pub(super) fn unsupported(message: &'static str) -> BackendError {
    error(ErrorCode::UnsupportedModel, message)
}
pub(super) fn exhausted(message: &'static str) -> BackendError {
    error(ErrorCode::ResourceExhausted, message)
}
pub(super) fn unavailable(message: &'static str) -> BackendError {
    error(ErrorCode::BackendUnavailable, message)
}
