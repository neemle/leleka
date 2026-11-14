//! The Qwen3.5 CUDA engine as an [`EngineFamily`] of the composition root (STRA-338 S20). Starting it is the existing
//! `spawn_backend*` code; this file only gives the choice between its two product entry points a single typed door.
use super::{
    Backend, BackendError, NativeBackendConfig, OriginalServeOptions, spawn_backend, spawn_backend_original_serve,
};
use leleka_engine_core::family::EngineFamily;

/// The product engine: Qwen3.5 on the CUDA owner thread.
pub struct Qwen35Cuda;

/// How to start [`Qwen35Cuda`].
pub enum Qwen35CudaStart {
    /// The default native backend (`spawn_backend`); the preview path, so only with the `preview-path` feature.
    #[cfg(feature = "preview-path")]
    Native(NativeBackendConfig),
    /// The Original serve path (`spawn_backend_original_serve`), with its options.
    OriginalServe(NativeBackendConfig, OriginalServeOptions),
}

impl EngineFamily for Qwen35Cuda {
    type Config = Qwen35CudaStart;
    const NAME: &'static str = "qwen35-cuda";

    fn spawn(config: Qwen35CudaStart) -> Result<Box<dyn Backend>, BackendError> {
        match config {
            #[cfg(feature = "preview-path")]
            Qwen35CudaStart::Native(native) => spawn_backend(native),
            Qwen35CudaStart::OriginalServe(native, options) => spawn_backend_original_serve(native, options),
        }
    }
}
