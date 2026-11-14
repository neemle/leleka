//! The error of the GPU backend, with the weight kind its upload and shape errors name.

use super::fmt;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WeightKind {
    Q8_0,
    Mxfp4,
}

#[derive(Debug)]
pub enum GpuError {
    /// No suitable adapter, or the device could not be created.
    Unavailable(String),
    /// The operands do not fit the kernel (sizes, alignment) or a buffer limit.
    Shape(String),
    /// Reading a result back failed.
    Readback(String),
}

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable(m) => write!(f, "no usable GPU: {m}"),
            Self::Shape(m) => write!(f, "unsupported shape: {m}"),
            Self::Readback(m) => write!(f, "GPU readback failed: {m}"),
        }
    }
}

impl std::error::Error for GpuError {}
