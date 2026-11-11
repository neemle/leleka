//! Moved out of the parent module by STRA-338: EventSender, GenerationStream, StreamError.

#[allow(unused_imports)]
use super::*;

pub(super) enum EventSender {
    Unbounded(Sender<GenerationEvent>),
    Bounded(SyncSender<GenerationEvent>),
}

/// Consumer side. End-of-channel without a terminal event is a protocol error.
pub struct GenerationStream {
    pub(super) receiver: Receiver<GenerationEvent>,
    pub(super) receiver_closed: Arc<AtomicBool>,
    pub(super) terminal_seen: bool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum StreamError {
    MissingTerminal,
}
