//! The WebSocket of RFC 6455, in the shape this page needs.
//!
//! No WebSocket crate is in `Cargo.lock`, and this task adds no dependency, so the frames are read and written
//! here, over the socket hyper hands over after the upgrade. What the server does is deliberately small: it
//! sends text, pong and close frames, and it reads only to answer a ping and to notice that the client is
//! gone. A client message that is not a ping closes the socket, a client message bigger than
//! [`MAX_CLIENT_MESSAGE`] closes it, and a fragmented or unmasked one closes it: the page is read-only, and
//! there is nothing else for a socket to ask for.
use std::time::Duration;

use hyper::upgrade::Upgraded;
use hyper_util::rt::TokioIo;
use tokio::io::{AsyncReadExt, AsyncWriteExt, split};
use tokio::sync::mpsc;

use super::hub::{GOING_AWAY, Out, SocketGuard};

/// Bytes a client may send in one message. The page sends nothing but pings.
pub const MAX_CLIENT_MESSAGE: usize = 4096;

const OP_TEXT: u8 = 0x1;
const OP_BINARY: u8 = 0x2;
const OP_CLOSE: u8 = 0x8;
const OP_PING: u8 = 0x9;
const OP_PONG: u8 = 0xA;

/// The socket is gone: no close frame can be written.
const GONE: u16 = 0;
/// The peer broke the protocol (an unmasked or unknown frame).
const PROTOCOL: u16 = 1002;
/// A frame type this server does not speak.
const UNSUPPORTED: u16 = 1003;
/// A message the page is not allowed to send.
const POLICY: u16 = 1008;
/// A message bigger than [`MAX_CLIENT_MESSAGE`].
const TOO_BIG: u16 = 1009;
/// The longest length a two-byte frame header can carry.
const MAX_SHORT: usize = 65_535;
/// How long the writer gets to put a close frame on the wire before the socket is dropped.
const CLOSE_GRACE: Duration = Duration::from_millis(250);
/// How long the socket is drained before it is dropped.
const DRAIN_GRACE: Duration = Duration::from_millis(100);
/// Bytes drained before the socket is dropped. Enough for what a client has in flight, small enough that a
/// client that keeps sending cannot make the drain its own.
const DRAIN_BYTES: usize = 64 * 1024;

/// One frame the client sent, unmasked.
struct Frame {
    opcode: u8,
    payload: Vec<u8>,
}

/// The declared length of a frame, or the status that ends the socket for declaring too much.
async fn length<R: AsyncReadExt + Unpin>(reader: &mut R, first: u8) -> Result<u64, u16> {
    match first {
        0..=125 => Ok(u64::from(first)),
        126 => {
            let mut two = [0u8; 2];
            reader.read_exact(&mut two).await.map_err(|_| GONE)?;
            Ok(u64::from(u16::from_be_bytes(two)))
        }
        _ => {
            let mut eight = [0u8; 8];
            reader.read_exact(&mut eight).await.map_err(|_| GONE)?;
            Ok(u64::from_be_bytes(eight))
        }
    }
}

/// The next frame. `Err` is the status the socket ends with, [`GONE`] when the peer simply went away.
async fn read_frame<R: AsyncReadExt + Unpin>(reader: &mut R) -> Result<Frame, u16> {
    let mut head = [0u8; 2];
    reader.read_exact(&mut head).await.map_err(|_| GONE)?;
    let (last, opcode, masked) = (head[0] & 0x80 != 0, head[0] & 0x0f, head[1] & 0x80 != 0);
    let wide = length(reader, head[1] & 0x7f).await?;
    if wide > MAX_CLIENT_MESSAGE as u64 {
        return Err(TOO_BIG);
    }
    if !masked || !last {
        return Err(PROTOCOL);
    }
    let mut mask = [0u8; 4];
    reader.read_exact(&mut mask).await.map_err(|_| GONE)?;
    let mut payload = vec![0u8; wide as usize];
    reader.read_exact(&mut payload).await.map_err(|_| GONE)?;
    for (at, byte) in payload.iter_mut().enumerate() {
        *byte ^= mask[at % 4];
    }
    Ok(Frame { opcode, payload })
}

/// One frame from the server: never masked, always whole, with the length in the shortest form that fits.
async fn write_frame<W: AsyncWriteExt + Unpin>(writer: &mut W, opcode: u8, payload: &[u8]) -> std::io::Result<()> {
    let mut head = vec![0x80 | opcode];
    match payload.len() {
        len @ 0..=125 => head.push(len as u8),
        len @ 126..=MAX_SHORT => {
            head.push(126);
            head.extend_from_slice(&(len as u16).to_be_bytes());
        }
        len => {
            head.push(127);
            head.extend_from_slice(&(len as u64).to_be_bytes());
        }
    }
    writer.write_all(&head).await?;
    writer.write_all(payload).await?;
    writer.flush().await
}

/// What one client frame is worth: `None` to keep the socket, `Some` to end it with that status.
fn answer(tx: &mpsc::Sender<Out>, frame: Frame) -> Option<u16> {
    match frame.opcode {
        OP_PING => {
            let _ = tx.try_send(Out::Pong(frame.payload));
            None
        }
        // The page keeps its socket warm with a text `ping`: it is answered like a ping frame, and it is the
        // only text a client may send.
        OP_TEXT if frame.payload == b"ping" => {
            let _ = tx.try_send(Out::Pong(frame.payload));
            None
        }
        OP_PONG => None,
        OP_CLOSE => Some(GOING_AWAY),
        OP_TEXT => Some(POLICY),
        OP_BINARY => Some(UNSUPPORTED),
        _ => Some(PROTOCOL),
    }
}

/// Read away what the client has already sent before the socket is dropped. A socket closed with the peer's
/// bytes still in the buffer is reset instead of closed, and the close frame the page was promised would
/// never reach it. Bounded by time and by bytes, so a client that keeps writing cannot own the drain.
async fn drain<R: AsyncReadExt + Unpin>(reader: &mut R) {
    let mut sink = [0u8; 4096];
    let mut left = DRAIN_BYTES;
    let over = tokio::time::sleep(DRAIN_GRACE);
    tokio::pin!(over);
    while left > 0 {
        let take = left.min(sink.len());
        tokio::select! {
            _ = &mut over => break,
            got = reader.read(&mut sink[..take]) => match got {
                Ok(0) | Err(_) => break,
                Ok(read) => left -= read,
            },
        }
    }
}

/// The writing half of one socket: what the page was promised when it joined, and then whatever the hub
/// hands it. A queue that goes away means the connection task has ended.
async fn write_side<W: AsyncWriteExt + Unpin>(mut writer: W, mut rx: mpsc::Receiver<Out>, opening: Vec<String>) -> u16 {
    for message in &opening {
        if write_frame(&mut writer, OP_TEXT, message.as_bytes()).await.is_err() {
            return GONE;
        }
    }
    while let Some(out) = rx.recv().await {
        let written = match out {
            Out::Text(text) => write_frame(&mut writer, OP_TEXT, text.as_bytes()).await,
            Out::Pong(payload) => write_frame(&mut writer, OP_PONG, &payload).await,
            Out::Close(code) => {
                let _ = write_frame(&mut writer, OP_CLOSE, &code.to_be_bytes()).await;
                return code;
            }
        };
        if written.is_err() {
            return GONE;
        }
    }
    1000
}

/// Serve one socket until it, or the service, ends.
pub async fn run(guard: SocketGuard, rx: mpsc::Receiver<Out>, upgraded: Upgraded, opening: Vec<String>) {
    let (mut reader, writer) = split(TokioIo::new(upgraded));
    let tx = guard.sender();
    let mut stopped = guard.stopped();
    let mut writing = tokio::spawn(write_side(writer, rx, opening));
    let code = loop {
        tokio::select! {
            written = &mut writing => break written.unwrap_or(GONE),
            _ = stopped.changed() => break GOING_AWAY,
            frame = read_frame(&mut reader) => match frame {
                Ok(frame) => {
                    if let Some(code) = answer(&tx, frame) {
                        break code;
                    }
                }
                Err(code) => break code,
            },
        }
    };
    if code != GONE {
        let _ = tx.try_send(Out::Close(code));
        let _ = tokio::time::timeout(CLOSE_GRACE, &mut writing).await;
    }
    drain(&mut reader).await;
    writing.abort();
}
