//! Explicit unsupported binding shell; no model rows or forward/session dependency.
#![allow(dead_code)]

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum BindingError {
    Unsupported,
}

pub(crate) struct ModelBinding {
    private: (),
}

impl ModelBinding {
    pub(crate) fn bind() -> Result<Self, BindingError> {
        Err(BindingError::Unsupported)
    }
}
