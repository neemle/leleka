//! The scripted engine as an [`EngineFamily`], so the composition root starts it exactly as it starts the product
//! engine (`spawn::<EngineFake>`) and a test drives everything above the engine without a GPU, a model or a gRPC
//! server.
//!
//! It computes nothing and makes no statement about any model: what it returns is what the test scripted through the
//! [`ScriptedHandle`] it receives at start-up.

use std::sync::mpsc::{Receiver, Sender, channel};

use leleka_backend_api::{
    Backend, BackendError, ModelDescriptor,
    scripted::{ScriptedEngine, ScriptedHandle},
};
use leleka_engine_core::family::EngineFamily;

/// The scripted engine family.
pub struct EngineFake;

/// How to start [`EngineFake`]: the model it claims to serve and where to send the handle that scripts and observes it.
pub struct FakeStart {
    pub descriptor: ModelDescriptor,
    pub handle: Sender<ScriptedHandle>,
}

impl FakeStart {
    /// The fixture model of the scripted engine, and the receiving end of its handle.
    pub fn fixture() -> (Self, Receiver<ScriptedHandle>) {
        let (handle, receiver) = channel();
        (Self { descriptor: ScriptedEngine::fixture_descriptor(), handle }, receiver)
    }
}

impl EngineFamily for EngineFake {
    type Config = FakeStart;
    const NAME: &'static str = "engine-fake";

    fn spawn(config: FakeStart) -> Result<Box<dyn Backend>, BackendError> {
        let (engine, handle) = ScriptedEngine::new(config.descriptor);
        // the receiver may be gone when a test does not script the engine
        let _ = config.handle.send(handle);
        Ok(Box::new(engine))
    }
}

#[cfg(test)]
mod tests;
