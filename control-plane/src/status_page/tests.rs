//! The status page's tests: what is open without a key, what a socket may and may not do, what the server
//! pushes, and what the pushed data is never allowed to contain.
//!
//! The socket tests speak the protocol over a plain TCP connection rather than through a browser: the frames
//! are written by hand on the client side (masked, as the protocol asks of a client) so that the server's
//! framing, its limits and its read-only rule are checked against bytes, not against another copy of the same
//! implementation.
use std::time::Duration;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use crate::{
    app::AppState,
    status_page::{SOCKET_PATH, Sample},
};

mod protocol;
mod purity;
mod routes;

/// A `Sec-WebSocket-Key` of the shape the protocol asks for.
pub(super) const WS_KEY: &str = "dGhlIHNhbXBsZSBub25jZQ==";
/// The `Sec-WebSocket-Accept` the RFC gives for that key.
pub(super) const WS_ACCEPT: &str = "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=";

/// How long a client waits for a frame it was promised. A frame that never comes is a failed test, not a
/// test that runs until the suite is stopped.
const READ_GRACE: Duration = Duration::from_secs(5);

/// Serve `state` on a loopback port; the handle stops it.
pub(super) async fn serve(state: AppState) -> (String, tokio::task::JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, crate::app::router(state)).await;
    });
    (base, server)
}

/// The authority (`host:port`) of a `http://host:port` base.
pub(super) fn authority(base: &str) -> String {
    base.trim_start_matches("http://").to_owned()
}

/// A client that speaks the bytes of the protocol, not a library.
pub(super) struct Raw {
    io: TcpStream,
}

impl Raw {
    pub(super) async fn connect(base: &str) -> Self {
        Self { io: TcpStream::connect(authority(base)).await.unwrap() }
    }

    pub(super) async fn write(&mut self, bytes: &[u8]) {
        self.io.write_all(bytes).await.unwrap();
        self.io.flush().await.unwrap();
    }

    /// Read the response head: everything up to and including the blank line that ends it.
    pub(super) async fn head(&mut self) -> String {
        let mut read = [0u8; 1];
        let mut got = Vec::new();
        let ended = tokio::time::timeout(READ_GRACE, async {
            while !got.ends_with(b"\r\n\r\n") {
                if self.io.read(&mut read).await.unwrap() == 0 {
                    break;
                }
                got.push(read[0]);
            }
        })
        .await;
        if ended.is_err() {
            panic!("the server sent no response head within {READ_GRACE:?}");
        }
        String::from_utf8(got).unwrap()
    }

    pub(super) async fn bytes(&mut self, count: usize) -> Vec<u8> {
        let mut want = vec![0u8; count];
        let read = tokio::time::timeout(READ_GRACE, self.io.read_exact(&mut want)).await;
        assert!(read.is_ok(), "the server sent no {count} bytes within {READ_GRACE:?}");
        read.unwrap().unwrap();
        want
    }

    /// The handshake the page's script performs, in the shape a browser sends it.
    pub(super) async fn upgrade(base: &str, path: &str) -> (Self, String) {
        let mut client = Self::connect(base).await;
        let request = format!(
            "GET {path} HTTP/1.1\r\nHost: {host}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\
             Sec-WebSocket-Key: {WS_KEY}\r\nSec-WebSocket-Version: 13\r\n\r\n",
            path = path,
            host = authority(base)
        );
        client.write(request.as_bytes()).await;
        let head = client.head().await;
        (client, head)
    }

    /// One client frame: masked, whole, with a length the tests never make long enough to need more.
    pub(super) async fn frame(&mut self, opcode: u8, payload: &[u8]) {
        let mask = [0x12u8, 0x34, 0x56, 0x78];
        let mut out = vec![0x80 | opcode];
        match payload.len() {
            len @ 0..=125 => out.push(0x80 | len as u8),
            len => {
                out.push(0x80 | 126);
                out.extend_from_slice(&(len as u16).to_be_bytes());
            }
        }
        out.extend_from_slice(&mask);
        out.extend(payload.iter().enumerate().map(|(at, byte)| *byte ^ mask[at % 4]));
        self.write(&out).await;
    }

    /// One server frame: never masked, and the length in the form the server writes it.
    pub(super) async fn message(&mut self) -> (u8, Vec<u8>) {
        let head = self.bytes(2).await;
        let wide = match head[1] & 0x7f {
            126 => {
                let two: [u8; 2] = self.bytes(2).await.try_into().unwrap();
                u16::from_be_bytes(two) as usize
            }
            127 => {
                let eight: [u8; 8] = self.bytes(8).await.try_into().unwrap();
                usize::try_from(u64::from_be_bytes(eight)).unwrap()
            }
            short => short as usize,
        };
        (head[0] & 0x0f, self.bytes(wide).await)
    }

    /// The next text frame, as the JSON the page would be given.
    pub(super) async fn text(&mut self) -> serde_json::Value {
        let (opcode, payload) = self.message().await;
        assert_eq!(opcode, 0x1, "the server sent a frame that is not text");
        serde_json::from_slice(&payload).unwrap()
    }
}

/// A socket that has been upgraded and has taken the two frames the server always sends first.
pub(super) async fn joined(base: &str) -> Raw {
    let (mut socket, head) = Raw::upgrade(base, SOCKET_PATH).await;
    assert!(head.starts_with("HTTP/1.1 101"), "the socket was not upgraded: {head}");
    assert_eq!(socket.text().await["t"], "hello", "the first frame was not the hello");
    assert_eq!(socket.text().await["t"], "history", "the second frame was not the history");
    socket
}

/// A sample with nothing in it but its moment, for the tests that count frames.
pub(super) fn sample_at(at_ms: u64) -> Sample {
    Sample {
        at_ms,
        ready: true,
        worker: crate::worker::WorkerState::Ready,
        uptime_s: 1,
        queue_used: 0,
        queue_capacity: 0,
        generating: false,
        generating_ms: 0,
        queued: 0,
        context_tokens: None,
        context_max: None,
        prompt_tokens: None,
        reused_tokens: None,
        reuse_rate: None,
        prefill_tps: None,
        decode_tps: None,
        cache_blocks: None,
        cache_used_mib: None,
        cache_budget_mib: None,
        cache_hits: None,
        cache_misses: None,
        ram_free_mib: None,
        gpu_power_w: None,
        gpu_temp_c: None,
        gpu_clock_mhz: None,
    }
}

/// Frames a client is given before an event the server pushes on its own can be expected. The sampler ticks
/// once a second, so this is a few seconds of frames rather than an unbounded wait.
const FRAMES_TO_WAIT: usize = 12;

/// The next frame of kind `kind`, with the frames that came before it skipped over.
pub(super) async fn until(socket: &mut Raw, kind: &str) -> serde_json::Value {
    for _ in 0..FRAMES_TO_WAIT {
        let frame = socket.text().await;
        if frame["t"] == kind {
            return frame;
        }
    }
    panic!("no {kind} frame among the first {FRAMES_TO_WAIT}");
}
