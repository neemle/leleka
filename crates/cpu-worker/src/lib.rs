//! The Leleka CPU inference worker: a gpt-oss decoder on the AVX2 / AVX-VNNI kernels, served over the
//! control plane's stdin/stdout line protocol.

pub mod engine;
pub mod protocol;
pub mod serve;
mod settings;
pub mod slots;
