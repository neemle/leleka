//! `EngineClient` over the command channel.

use std::{sync::Arc, time::Duration};

use tokio::sync::mpsc;

use super::SystemClock;
use crate::{
    ports::{BoxFuture, EngineClient, SharedClock, SharedEngine},
    queue::{self, Error},
    worker::GenerationCommand,
};

pub struct ChannelEngine {
    sender: mpsc::Sender<GenerationCommand>,
    clock: SharedClock,
}

impl ChannelEngine {
    pub fn new(sender: mpsc::Sender<GenerationCommand>, clock: SharedClock) -> Self {
        Self { sender, clock }
    }

    /// A command channel of `capacity` places and its engine; the worker side reads the receiver.
    pub fn channel(
        capacity: usize,
        clock: SharedClock,
    ) -> (SharedEngine, mpsc::Receiver<GenerationCommand>) {
        let (sender, receiver) = mpsc::channel(capacity);
        (Arc::new(Self::new(sender, clock)), receiver)
    }

    /// The engine of a channel with the system clock.
    pub fn shared(sender: mpsc::Sender<GenerationCommand>) -> SharedEngine {
        Arc::new(Self::new(sender, SystemClock::shared()))
    }
}

impl EngineClient for ChannelEngine {
    fn submit(
        &self,
        command: GenerationCommand,
        budget: Option<Duration>,
    ) -> BoxFuture<'_, Result<(), Error>> {
        Box::pin(queue::enqueue_with(
            &self.sender,
            command,
            budget,
            self.clock.clone(),
        ))
    }

    fn queue_capacity(&self) -> usize {
        self.sender.max_capacity()
    }

    fn queue_used(&self) -> usize {
        self.sender.max_capacity() - self.sender.capacity()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        wire::Generate,
        worker::{GenerationCommand, GenerationResult},
    };
    use tokio::sync::oneshot;

    fn command() -> GenerationCommand {
        let (result, _received) = oneshot::channel();
        GenerationCommand {
            queue: None,
            activity: None,
            request: Generate::default(),
            result: GenerationResult::Buffered(result),
        }
    }

    #[tokio::test]
    async fn submit_puts_the_command_on_the_channel_and_reports_the_queue() {
        let (sender, mut receiver) = mpsc::channel(4);
        let engine = ChannelEngine::shared(sender);
        assert_eq!((engine.queue_capacity(), engine.queue_used()), (4, 0));
        engine.submit(command(), None).await.unwrap();
        assert_eq!(engine.queue_used(), 1);
        assert!(receiver.recv().await.is_some());
        drop(receiver);
        assert_eq!(engine.submit(command(), None).await, Err(Error::Closed));
    }
}
