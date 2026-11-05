//! Ports of the HTTP/Responses gateway (STRA-338 S16).
//!
//! A port is a small trait the gateway domain (the Responses and server handlers) talks to. The adapters behind them
//! are the channel to the engine worker, the in-memory/disk response history, the system clock, the MCP servers
//! and the resident image encoder. `AppState` holds `Arc<dyn Port>`, never a concrete adapter; `main` is the only
//! place that picks adapters. `fakes` has an in-memory adapter for each port, for tests that need no process, no
//! socket and no disk.
//!
//! The ports are called once per request (`EngineClient::submit`, `ResponseStore::*`, `VisionEncoder::*`,
//! `ToolHub::call`) or once per process. None of them is called per token or per stream event: the streaming loops
//! read the plain `mpsc` channel of the command and never go through a trait object.
//!
//! `docs/architecture/gateway-ports.md` has the port list and the dependency picture.

pub mod clock;
pub mod engine;
pub mod fakes;
pub mod response_store;
pub mod tool_hub;
pub mod vision;

/// What an object-safe async method returns: a boxed future that may borrow from `self` and its arguments.
pub type BoxFuture<'a, T> = std::pin::Pin<Box<dyn std::future::Future<Output = T> + Send + 'a>>;

pub use clock::{Clock, SharedClock};
pub use engine::{EngineClient, SharedEngine};
pub use response_store::{ResponseStore, SharedResponseStore};
pub use tool_hub::{SharedToolHub, ToolHub};
pub use vision::{SharedVisionEncoder, VisionEncoder};
