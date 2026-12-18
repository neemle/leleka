//! Who is watching the page, and what the server has to say to them.
//!
//! The hub holds the 30-minute ring, the slower series kept beside it, the busy periods of the engine and the
//! open sockets. The sampler hands it a sample; the hub keeps it and hands it on. A socket has a short queue in
//! front of it: when that queue is full the hub drops the frame for that one client instead of waiting, so a
//! browser on a bad link cannot slow the sampler or the other clients, and a client that has gone away is
//! noticed when its own write fails.
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};

use serde_json::{Value, json};
use tokio::sync::{mpsc, watch};

use super::{
    activity::Activity,
    host,
    machine::Disk,
    rates::Span,
    ring::{Cores, Ring, WINDOW_SECS},
    snapshot::{Header, Sample, System},
};
use crate::request_log::{Row, Rows};

/// Sockets the page may have open at once, for the whole process.
pub const MAX_SOCKETS: usize = 8;
/// Frames queued for one socket before the hub starts skipping them.
const SOCKET_QUEUE: usize = 16;
/// The rows a socket is shown when it joins.
pub const ROWS_ON_JOIN: usize = 50;
/// Why the server closes a socket when the service stops: going away, the client may reconnect.
pub const GOING_AWAY: u16 = 1001;

/// One frame the server sends to a socket.
#[derive(Clone, Debug)]
pub enum Out {
    /// A JSON message: `hello`, `history`, `cores`, `sample`, `request`, `busy` or `disk`.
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
    cores: Cores,
    activity: Mutex<Activity>,
    disk: Mutex<Option<Disk>>,
    /// What the machine is, read once here - when the service builds its state, before it serves anything -
    /// and kept for every socket that joins. The hub owns it so that no module has to keep a global.
    system: Mutex<System>,
    closing: AtomicBool,
    stopped: watch::Sender<bool>,
}

impl Default for StatusHub {
    fn default() -> Self {
        let (stopped, _) = watch::channel(false);
        Self {
            sockets: Mutex::new(Sockets::default()),
            ring: Ring::default(),
            cores: Cores::default(),
            activity: Mutex::new(Activity::default()),
            disk: Mutex::new(None),
            system: Mutex::new(host::system()),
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

    /// One finished request, to everyone watching, and the busy period it belongs to.
    pub fn publish_request(&self, row: &Row) {
        self.note_activity(|activity| activity.note_request(row));
        self.broadcast(text(&json!({"t": "request", "r": row})));
        self.publish_span();
    }

    /// The engine started or stopped generating: the busy strip follows, and the page is told at once rather
    /// than at the next sample.
    pub fn note_generating(&self, generating: bool, at_ms: u64) {
        self.note_activity(|activity| if generating { activity.started(at_ms) } else { activity.ended(at_ms) });
        self.publish_span();
    }

    fn note_activity(&self, what: impl FnOnce(&mut Activity)) {
        let Ok(mut activity) = self.activity.lock() else {
            return;
        };
        what(&mut activity);
    }

    fn publish_span(&self) {
        let span = self.activity.lock().ok().and_then(|activity| activity.newest());
        if let Some(span) = span {
            self.broadcast(text(&json!({"t": "busy", "s": span})));
        }
    }

    /// The share of the last minute the engine was busy, for the tile and the chart.
    pub fn busy_percent(&self, now_ms: u64) -> Option<f64> {
        let Ok(mut activity) = self.activity.lock() else {
            return None;
        };
        activity.prune(now_ms);
        activity.busy_percent(now_ms)
    }

    /// The cached share of the prompt tokens of the requests that finished in the last minute, in percent, and
    /// how many requests those were. Both are the last minute of the request rows, which is what the reuse tile
    /// and the per-minute chart say they measure.
    pub fn minute_of_requests(&self, now_ms: u64) -> (Option<f64>, u64) {
        let Ok(mut activity) = self.activity.lock() else {
            return (None, 0);
        };
        activity.prune(now_ms);
        (activity.reuse_percent(now_ms), activity.requests_in_minute(now_ms))
    }

    /// One row of the per-core heat strip.
    pub fn publish_cores(&self, at_ms: u64, load: &[u8]) {
        self.cores.push(at_ms, load);
        self.broadcast(text(&json!({"t": "cores", "at_ms": at_ms, "load": load})));
    }

    /// The disk bar, walked once a minute. The newest one is kept, because a socket that joins must be able
    /// to draw it before the next walk.
    pub fn publish_disk(&self, disk: &Disk) {
        if let Ok(mut kept) = self.disk.lock() {
            *kept = Some(*disk);
        }
        self.broadcast(text(&json!({"t": "disk", "d": disk})));
    }

    /// The machine block kept here: what this host said about itself when the service started.
    pub fn system(&self) -> System {
        self.system.lock().map(|kept| (*kept).clone()).unwrap_or_default()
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

    /// The frames a socket gets before anything else: which service and machine this is, and the 30 minutes
    /// behind it - the samples, the finished requests, the busy periods, the last disk walk and the heat strip.
    pub fn opening(&self, header: &Header, rows: &[Row]) -> Vec<String> {
        let history = json!({
            "t": "history",
            "window_s": WINDOW_SECS,
            "samples": self.ring.all(),
            "requests": rows,
            "spans": self.spans(),
            "disk": self.disk.lock().ok().and_then(|disk| *disk),
            "cores": self.cores.all(),
        });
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

    /// The busy periods inside the window.
    pub fn spans(&self) -> Vec<Span> {
        match self.activity.lock() {
            Ok(activity) => activity.spans(leleka_obs::now_ms()),
            Err(_) => Vec::new(),
        }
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
