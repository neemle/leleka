//! The error type of the OpenVINO binding.

#[allow(unused_imports)]
use super::*;

#[derive(Debug)]
pub enum Error {
    /// The library or one of its symbols could not be loaded.
    Load(String),
    /// An OpenVINO call returned a failure status.
    Call {
        what: &'static str,
        status: i32,
        message: String,
    },
    /// Arguments that cannot be valid (sizes, shapes).
    Invalid(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Load(m) => write!(f, "cannot load OpenVINO: {m}"),
            Self::Call { what, status, message } => write!(f, "{what} failed (status {status}): {message}"),
            Self::Invalid(m) => write!(f, "invalid argument: {m}"),
        }
    }
}

impl std::error::Error for Error {}
