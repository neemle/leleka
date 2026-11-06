//! The error of reading a GGUF file.

#[allow(unused_imports)]
use super::*;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum GgufError {
    Io(String),
    BadMagic,
    UnsupportedVersion(u32),
    Truncated(&'static str),
    LimitExceeded(&'static str),
    InvalidUtf8,
    InvalidValueType(u32),
    DuplicateKey(String),
    DuplicateTensor(String),
    BadAlignment(u64),
    UnknownTensorType { tensor: String, code: u32 },
    BadShape(String),
    OffsetOutOfRange(String),
    MisalignedOffset(String),
    Overlap(String, String),
}

impl GgufError {
    /// The first variants: the header.
    fn fmt_header(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::BadMagic => f.write_str("not a GGUF file (bad magic)"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported GGUF version {v}"),
            Self::Truncated(what) => write!(f, "truncated GGUF header while reading {what}"),
            Self::LimitExceeded(what) => write!(f, "GGUF header exceeds the limit for {what}"),
            other => other.fmt_names(f),
        }
    }

    /// Strings, value types, duplicates and alignment.
    fn fmt_names(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidUtf8 => f.write_str("string is not valid UTF-8"),
            Self::InvalidValueType(t) => write!(f, "invalid metadata value type {t}"),
            Self::DuplicateKey(k) => write!(f, "duplicate metadata key {k:?}"),
            Self::DuplicateTensor(n) => write!(f, "duplicate tensor name {n:?}"),
            Self::BadAlignment(a) => write!(f, "invalid tensor data alignment {a}"),
            other => other.fmt_tensor(f),
        }
    }

    /// The tensor table: type codes, shapes and offsets.
    fn fmt_tensor(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownTensorType { tensor, code } => {
                write!(f, "tensor {tensor:?} has unknown type code {code}")
            }
            Self::BadShape(n) => write!(f, "tensor {n:?} has an invalid shape for its type"),
            Self::OffsetOutOfRange(n) => write!(f, "tensor {n:?} lies outside the file"),
            Self::MisalignedOffset(n) => write!(f, "tensor {n:?} offset is not aligned"),
            Self::Overlap(a, b) => write!(f, "tensors {a:?} and {b:?} overlap"),
            other => other.fmt_header(f),
        }
    }
}

impl fmt::Display for GgufError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.fmt_header(f)
    }
}

impl std::error::Error for GgufError {}
