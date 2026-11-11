//! The engine family seam: what the composition root needs to start an engine, whatever model family and device sit
//! behind it. A family is a zero-sized marker that knows its start-up configuration and how to turn it into a running
//! [`Backend`]; the composition root is generic over it (`spawn::<F>`), so the choice of family is one `match` and
//! every family below it is monomorphised, with no trait object between the root and the family's own code.
//!
//! Adapters: `leleka_runtime::backend::Qwen35Cuda` (the product engine) and `leleka-engine-fake` (a scripted engine for
//! GPU-free tests).

use leleka_backend_api::{Backend, BackendError};

/// One model family on one device stack.
pub trait EngineFamily {
    /// Everything the family needs to start; owned by the caller until [`EngineFamily::spawn`].
    type Config;
    /// Stable name for logs and status.
    const NAME: &'static str;

    /// Start the engine; the returned backend owns its device state and threads.
    fn spawn(config: Self::Config) -> Result<Box<dyn Backend>, BackendError>;
}

/// Start the engine of family `F`.
pub fn spawn<F: EngineFamily>(config: F::Config) -> Result<Box<dyn Backend>, BackendError> {
    F::spawn(config)
}
