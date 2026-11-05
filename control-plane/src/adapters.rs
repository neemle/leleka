//! Adapters of the gateway ports (STRA-338 S16): the real implementations `main` composes.
//!
//! * `channel_engine`: `EngineClient` over the `mpsc` channel the worker supervisors, the runtime backend worker and the
//!   pool dispatcher read.
//! * `system_clock`: `Clock` over the operating system.
//! * `mcp_tool_hub`: `ToolHub` over `mcp::Hub`.
//! * `vision_encoder`: `VisionEncoder` over the `strata-vision` process (`vision::Vision`).
//!
//! The response store adapter lives with the history it wraps, in `responses::history_adapter`.

pub mod channel_engine;
pub mod mcp_tool_hub;
pub mod system_clock;
pub mod vision_encoder;

pub use channel_engine::ChannelEngine;
pub use system_clock::SystemClock;
