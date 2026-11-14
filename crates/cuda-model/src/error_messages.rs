//! The messages and `Display` of [`Error`] (moved out of `leleka-cuda-driver` by STRA-338 S24).

use crate::Error;
use std::fmt;

impl Error {
    fn environment_message(&self) -> Option<&'static str> {
        Some(match self {
            Self::Disabled => "CUDA Driver feature is disabled",
            Self::UnsupportedPlatform => "CUDA Driver requires Linux with 64-bit pointers",
            Self::LibraryUnavailable => "cannot load libcuda.so.1",
            Self::InvalidOrdinal => "device ordinal must be nonnegative",
            Self::HostAllocation => "cannot allocate owned host staging memory",
            Self::ContextPoisoned => "context is poisoned after uncertain completion or restoration",
            Self::UnexpectedContext => "CUDA pop returned a different context",
            _ => return None,
        })
    }
    fn validation_message(&self) -> Option<&'static str> {
        self.shape_message().or_else(|| self.operand_message())
    }
    fn shape_message(&self) -> Option<&'static str> {
        Some(match self {
            Self::ContextMismatch => "buffers must belong to this exact context",
            Self::InvalidVectorShape => "vector shape must be nonempty f32 bytes with a bounded u32 count/grid",
            Self::InvalidMatvecShape => "matvec requires exact nonempty bounded row-major f32 shapes",
            Self::InvalidQ5KProjectionShape => "Q5_K projection requires exact bounded row-major single-column shapes",
            Self::InvalidQ6KProjectionShape => "Q6_K projection requires exact bounded row-major single-column shapes",
            Self::UnsupportedProjection => "projection format is not integrated",
            Self::UnsupportedQwenOperation => "Qwen operation has no qualified fixed asset",
            Self::InvalidQwenShape => "Qwen operation requires its exact pinned topology and byte layout",
            _ => return None,
        })
    }
    fn operand_message(&self) -> Option<&'static str> {
        Some(match self {
            Self::InvalidBf16ProjectionShape => "BF16 projection requires exact bounded rows and positive even columns",
            Self::InvalidProjectionShape => "projection requires exact bounded packed single-column shapes",
            Self::InvalidQ8Activation => "activation cannot be represented by native Q8_1",
            Self::NonFiniteMmqOutput(_) => "MMQ produced a nonfinite stage output",
            Self::OutputAliasesInput => "output must not alias an input",
            Self::InvalidSize => "byte size must be nonzero and fit isize",
            Self::BudgetExceeded => "allocation exceeds context byte budget",
            _ => return None,
        })
    }
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(message) = self.environment_message().or_else(|| self.validation_message()) {
            return f.write_str(message);
        }
        self.fmt_dynamic(f)
    }
}
impl Error {
    fn fmt_dynamic(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingSymbol(symbol) => write!(f, "missing CUDA Driver symbol {symbol}"),
            Self::InvalidDriverValue(operation) => {
                write!(f, "{operation} returned an invalid handle on success")
            }
            Self::Driver { operation, code } => {
                write!(f, "{operation} failed with CUDA code {code}")
            }
            Self::ShapeMismatch { expected, actual } => {
                write!(f, "byte shape mismatch: expected {expected}, got {actual}")
            }
            Self::GraphOutOfMemory { window: 0 } => f.write_str(
                "the verifier commit graph did not fit in device memory \
                 (cuGraphInstantiateWithFlags: out of memory)",
            ),
            Self::GraphOutOfMemory { window } => write!(
                f,
                "the verifier window graph T={window} did not fit in device memory \
                 (cuGraphInstantiateWithFlags: out of memory)"
            ),
            Self::Multiple { primary, secondary } => {
                write!(f, "{primary}; subsequent error: {secondary}")
            }
            _ => unreachable!("static errors have a message"),
        }
    }
}
impl std::error::Error for Error {}
