//! In-memory adapters of the gateway ports, for tests: no process, no socket, no disk, no real time.

mod clock;
mod engine;
mod store;
mod tool_hub;
mod vision;

pub use clock::ManualClock;
pub use engine::{Script, ScriptedEngine};
pub use store::MemoryResponseStore;
pub use tool_hub::FakeToolHub;
pub use vision::FakeVisionEncoder;
