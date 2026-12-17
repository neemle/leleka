//! The built-in status page: `GET /ui-stats` serves one self-contained HTML file, and the page opens a
//! WebSocket to `GET /ui-stats/stream`. Both answer without an API key; they are the only routes that do
//! (auth.rs names them exactly, never by prefix).
//!
//! The server is the one that speaks: a sampler task takes one sample of the process a second, keeps the last
//! 30 minutes of them in a ring, and pushes every new sample and every finished request to whoever is
//! watching. A socket that joins gets the whole 30-minute history first, so the charts are full before the
//! first new sample arrives and refill by themselves after a restart of the service.
//!
//! What a socket may do is nothing: a client message other than a ping closes it. The snapshot is built from a
//! typed struct whose fields are numbers, booleans and enums (`snapshot.rs`), so a prompt, an answer, a tool
//! argument, a key, a path, a client address or a session tag cannot reach the page by construction; the tests
//! in `tests.rs` also look for those strings in what is actually sent.

mod handshake;
mod hub;
mod page;
mod ring;
mod routes;
mod sampler;
mod snapshot;
mod socket;

/// The page. No key.
pub const PAGE_PATH: &str = "/ui-stats";
/// The WebSocket the page opens. No key. Named apart from the page so that the keyless pair is two exact
/// paths and no route under `/ui-stats/` becomes open by a prefix match.
pub const SOCKET_PATH: &str = "/ui-stats/stream";

pub use hub::StatusHub;
pub use routes::{page_route, socket_route};
pub use sampler::run as sampler_run;
pub use snapshot::Sample;

#[cfg(test)]
mod tests;
