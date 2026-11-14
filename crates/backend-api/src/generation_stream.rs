//! `GenerationStream`, the `EventSender` that feeds it and the `StreamError` a consumer sees.
//! A file of its own: the one channel type the backends and the gateway share.

use super::{Arc, AtomicBool, GenerationEvent, Receiver, Sender, SyncSender};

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
