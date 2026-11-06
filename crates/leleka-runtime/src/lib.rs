//! Facade of the serving runtime (STRA-338 S22). The Qwen3.5 CUDA engine lives in `leleka-engine-qwen35-cuda`; the binaries
//! and the gateway keep importing `leleka_runtime::...`, which is this re-export, so the engine crate can change without a
//! change to its users. The engine-independent policy is in `leleka-engine-core`.

pub use leleka_engine_qwen35_cuda::*;
