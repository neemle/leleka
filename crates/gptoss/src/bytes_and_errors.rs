//! The byte source of a model file and the error of loading or running a model.

#[allow(unused_imports)]
use super::*;

/// The bytes of a model file: a memory mapping, or a buffer in tests.
pub trait ModelBytes: Send + Sync + 'static {
    fn bytes(&self) -> &[u8];
}

impl ModelBytes for Vec<u8> {
    fn bytes(&self) -> &[u8] {
        self
    }
}

impl ModelBytes for leleka_cpu_sys::mapping::Mapping {
    fn bytes(&self) -> &[u8] {
        self.as_bytes()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelError {
    Missing(String),
    Invalid(String),
    Unsupported(String),
    ContextFull { position: usize, capacity: usize },
    TokenOutOfRange(u32),
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Missing(what) => write!(f, "model file lacks {what}"),
            Self::Invalid(what) => write!(f, "invalid model: {what}"),
            Self::Unsupported(what) => write!(f, "unsupported: {what}"),
            Self::ContextFull { position, capacity } => {
                write!(f, "position {position} exceeds the context capacity {capacity}")
            }
            Self::TokenOutOfRange(t) => write!(f, "token {t} is outside the vocabulary"),
        }
    }
}

impl std::error::Error for ModelError {}
