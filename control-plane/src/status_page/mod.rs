//! The built-in status page: `GET /ui-stats` serves one self-contained HTML file, and the page opens a
//! WebSocket to `GET /ui-stats/stream`. Both answer without an API key; they are the only routes that do
//! (auth.rs names them exactly, never by prefix).
//!
//! The server is the one that speaks: a sampler task reads the process several times a second, keeps the last
//! 30 minutes of samples in a ring, and pushes every new sample, every finished request, every busy period and
//! the slower series to whoever is watching. A socket that joins gets the whole 30-minute history first, so the
//! charts are full before the first new sample arrives and refill by themselves after a restart of the service.
//!
//! What a socket may do is nothing: a client message other than a ping closes it. The snapshot is built from a
//! typed struct whose fields are numbers, booleans and enums (`snapshot.rs`), so a prompt, an answer, a tool
//! argument, a key, a path, a client address or a session tag cannot reach the page by construction; the tests
//! in `tests.rs` also look for those strings in what is actually sent.
//!
//! A figure no source reports stays `None` and is drawn as a gap with the words "not reported". Nothing on this
//! page is estimated: a zero is a measurement that came back zero, and a gap is the absence of a measurement.

mod activity;
mod engine_read;
mod handshake;
mod host;
mod hub;
mod machine;
mod page;
mod rates;
mod ring;
mod routes;
mod sampler;
mod snapshot;
mod socket;

#[cfg(test)]
mod tests;

/// The page. No key.
pub const PAGE_PATH: &str = "/ui-stats";
/// The WebSocket the page opens. No key. Named apart from the page so that the keyless pair is two exact
/// paths and no route under `/ui-stats/` becomes open by a prefix match.
pub const SOCKET_PATH: &str = "/ui-stats/stream";

pub use hub::StatusHub;
pub use machine::Disk;
pub use rates::Span;
pub use ring::{CORE_STEP_SECS, MAX_CORE_ROWS, MAX_SAMPLES, WINDOW_SECS};
pub use routes::{page_route, socket_route};
pub use sampler::run as sampler_run;
pub use snapshot::{Header, Label, Sample, System};
