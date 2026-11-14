//! Pure text logic shared by the gateway (`strata-control`) and the desktop daemon (`strata-desktop-core`).
//!
//! These three modules used to live in `control-plane/src` and were compiled a second time into `desktop-core`
//! through `#[path]`. They need only `minijinja`, `serde`, `serde_json`, `sha2`, `regex` and `hex`, so they are a leaf
//! crate that both hosts use.

mod env_settings;
pub mod prompt;
pub mod response_tools;
pub mod tool_output;
