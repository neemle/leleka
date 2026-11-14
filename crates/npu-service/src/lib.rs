//! The Leleka NPU runtime's service: runs the matrix products of a gpt-oss prefill on the Intel NPU through
//! OpenVINO (`docs/npu-service.md`). It reads the model weights itself and exchanges activations with its
//! client through a shared file mapping, so the client (the CPU runtime's worker) neither loads OpenVINO nor
//! links anything from this crate (decision STRA-199 v2, D1 and E8).

pub mod engine;
pub mod env_settings;
pub mod expand;
pub mod graph;
pub mod protocol;
