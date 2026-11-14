//! The error type of the CUDA driver crate. Its messages live in `error_messages.rs`.

/// Errors retain CUDA operation names/codes and any subsequent cleanup errors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    Disabled,
    UnsupportedPlatform,
    LibraryUnavailable,
    MissingSymbol(&'static str),
    InvalidDriverValue(&'static str),
    Driver {
        operation: &'static str,
        code: i32,
    },
    ContextMismatch,
    InvalidVectorShape,
    InvalidMatvecShape,
    InvalidQ5KProjectionShape,
    InvalidQ6KProjectionShape,
    InvalidQ8Activation,
    NonFiniteMmqOutput(&'static str),
    UnsupportedProjection,
    UnsupportedQwenOperation,
    InvalidQwenShape,
    InvalidBf16ProjectionShape,
    InvalidProjectionShape,
    OutputAliasesInput,
    InvalidOrdinal,
    InvalidSize,
    BudgetExceeded,
    ShapeMismatch {
        expected: usize,
        actual: usize,
    },
    HostAllocation,
    ContextPoisoned,
    UnexpectedContext,
    /// A verifier graph did not fit in device memory when it was instantiated (upstream a8c1d4b7). The context is
    /// intact and the verifier holds the windows recorded before it: `window` is the T of the window graph that did not
    /// fit, 0 for the commit graph (recorded after every window). A caller can record again with fewer windows.
    GraphOutOfMemory {
        window: usize,
    },
    Multiple {
        primary: Box<Error>,
        secondary: Box<Error>,
    },
}
pub type Result<T> = std::result::Result<T, Error>;
