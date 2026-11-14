//! Pure text logic shared by the gateway (`leleka-control-plane`) and the desktop daemon (`leleka-engine-host`).
//!
//! These three modules used to live in `control-plane/src` and were compiled a second time into `desktop-core`
//! through `#[path]`. They need only `minijinja`, `serde`, `serde_json`, `sha2`, `regex` and `hex`, so they are a leaf
//! crate that both hosts use.

mod env_settings;
pub mod prompt;
pub mod response_tools;
pub mod tool_output;
