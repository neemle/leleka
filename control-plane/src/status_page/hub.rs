//! Who is watching the page, and what the server has to say to them.
//!
//! The hub holds the 30-minute ring and the open sockets. The sampler hands it a sample; the hub keeps it and
//! hands it on. A socket has a short queue in front of it: when that queue is full the hub drops the frame for
//! that one client instead of waiting, so a browser on a bad link cannot slow the sampler or the other clients,
//! and a client that has gone away is noticed when its own write fails.
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};

use serde_json::{Value, json};
use tokio::sync::{mpsc, watch};

use super::ring::{Ring, WINDOW_SECS};
use super::snapshot::{Header, Sample};
use crate::request_log::{Row, Rows};

/// Sockets the page may have open at once, for the whole process.
pub const MAX_SOCKETS: usize = 8;
/// Frames queued for one socket before the hub starts skipping them.
const SOCKET_QUEUE: usize = 8;
/// The rows a socket is shown when it joins.
pub const ROWS_ON_JOIN: usize = 50;
/// Why the server closes a socket when the service stops: going away, the client may reconnect.
pub const GOING_AWAY: u16 = 1001;

/// One frame the server sends to a socket.
#[derive(Clone, Debug)]
pub enum Out {
    /// A JSON message: `hello`, `history`, `sample` or `request`.
    Text(String),
    /// The answer to a client ping.
    Pong(Vec<u8>),
    /// Close the socket with this status.
    Close(u16),
}

#[derive(Default)]
struct Sockets {
    slots: Vec<(u64, mpsc::Sender<Out>)>,
    next_id: u64,
}

/// The page's side of the process: the history, and whoever is watching it.
pub struct StatusHub {
    sockets: Mutex<Sockets>,
    ring: Ring,
    closing: AtomicBool,
    stopped: watch::Sender<bool>,
}

impl Default for StatusHub {
    fn default() -> Self {
        let (stopped, _) = watch::channel(false);
        Self {
            sockets: Mutex::new(Sockets::default()),
            ring: Ring::default(),
            closing: AtomicBool::new(false),
            stopped,
        }
    }
}

/// One JSON message as the bytes of a frame. A message this server builds cannot fail to serialize.
fn text(message: &Value) -> String {
    serde_json::to_string(message).unwrap_or_else(|_| "{}".to_owned())
}

/// The guard that keeps a socket's place in the hub; dropping it takes the place away.
pub struct SocketGuard {
    id: u64,
    tx: mpsc::Sender<Out>,
    hub: Arc<StatusHub>,
}

impl SocketGuard {
    /// A sender for this socket's queue, for the side that answers a ping.
    pub fn sender(&self) -> mpsc::Sender<Out> {
        self.tx.clone()
    }

    /// Changes once the service has started to stop, so the socket closes instead of holding the shutdown.
    pub fn stopped(&self) -> watch::Receiver<bool> {
        self.hub.stopped()
    }
}

impl Drop for SocketGuard {
    fn drop(&mut self) {
        self.hub.detach(self.id);
    }
}

impl StatusHub {
    /// Keep the sample and show it to everyone watching.
    pub fn publish(&self, sample: &Sample) {
        self.ring.push(*sample);
        self.broadcast(text(&json!({"t": "sample", "s": sample})));
    }

    /// One finished request, to everyone watching.
    pub fn publish_request(&self, row: &Row) {
        self.broadcast(text(&json!({"t": "request", "r": row})));
    }

    fn broadcast(&self, frame: String) {
        let Ok(sockets) = self.sockets.lock() else {
            return;
        };
        for (_, tx) in sockets.slots.iter() {
            // A full queue is a client that cannot keep up: it skips this frame, the server does not wait.
            let _ = tx.try_send(Out::Text(frame.clone()));
        }
    }

    /// The frames a socket gets before anything else: which service this is, and the history behind it.
    pub fn opening(&self, header: &Header, rows: &[Row]) -> Vec<String> {
        let history = json!({"t": "history", "window_s": WINDOW_SECS, "samples": self.ring.all(), "requests": rows});
        vec![text(&json!({"t": "hello", "h": header})), text(&history)]
    }

    /// The rows the page starts with: the last ones this process finished.
    pub fn recent_rows(&self, rows: &Rows) -> Vec<Row> {
        rows.last(ROWS_ON_JOIN)
    }

    /// The last 30 minutes, oldest first.
    pub fn history(&self) -> Vec<Sample> {
        self.ring.all()
    }

    /// Take a place for a new socket: `None` when the page already has as many as the server allows, or the
    /// service is stopping.
    pub fn attach(self: &Arc<Self>) -> Option<(SocketGuard, mpsc::Receiver<Out>)> {
        if self.closing.load(Ordering::Relaxed) {
            return None;
        }
        let mut sockets = self.sockets.lock().ok()?;
        if sockets.slots.len() >= MAX_SOCKETS {
            return None;
        }
        let (tx, rx) = mpsc::channel(SOCKET_QUEUE);
        let id = sockets.next_id;
        sockets.next_id += 1;
        sockets.slots.push((id, tx.clone()));
        Some((SocketGuard { id, tx, hub: self.clone() }, rx))
    }

    fn detach(&self, id: u64) {
        if let Ok(mut sockets) = self.sockets.lock() {
            sockets.slots.retain(|(slot, _)| *slot != id);
        }
    }

    /// Sockets open now.
    pub fn sockets(&self) -> usize {
        self.sockets.lock().map_or(0, |slots| slots.slots.len())
    }

    /// Tell every socket the service is going away, and let no new one in.
    pub fn close_all(&self) {
        self.closing.store(true, Ordering::Relaxed);
        let _ = self.stopped.send(true);
        if let Ok(sockets) = self.sockets.lock() {
            for (_, tx) in sockets.slots.iter() {
                let _ = tx.try_send(Out::Close(GOING_AWAY));
            }
        }
    }

    /// Changes once this service has started to stop; a socket watches it so that it closes instead of
    /// holding the connection open through the shutdown.
    pub fn stopped(&self) -> watch::Receiver<bool> {
        self.stopped.subscribe()
    }
}
