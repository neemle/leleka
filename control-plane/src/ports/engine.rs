//! The gateway's view of the engine: submit one generation, learn the size of the queue in front of it.

use std::time::Duration;

use super::BoxFuture;
use crate::{queue::Error, worker::GenerationCommand};

/// What `AppState` holds.
pub type SharedEngine = std::sync::Arc<dyn EngineClient>;

pub trait EngineClient: Send + Sync {
    /// Hand one generation to the engine. `Ok` means the engine side took it (and, with a `budget`, claimed it before
    /// the queue deadline); the events then arrive through `command.result`. `Err` says why it was not taken.
    fn submit(
        &self,
        command: GenerationCommand,
        budget: Option<Duration>,
    ) -> BoxFuture<'_, Result<(), Error>>;

    /// How many commands may wait in front of the engine (`/metrics`, `queue_capacity`).
    fn queue_capacity(&self) -> usize;

    /// How many of those places are taken now (`/metrics`, `queue_used`).
    fn queue_used(&self) -> usize;
}
