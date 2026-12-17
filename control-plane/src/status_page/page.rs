//! The page itself: one file of HTML with its style and script inside it.
//!
//! It is served as it stands, and `tests.rs` is what keeps that promise: no URL, no external script, font or
//! image, and no call that could ask another machine for anything. The charts are drawn here with inline SVG,
//! so the page needs nothing but the socket.

/// The whole page.
pub const HTML: &str = include_str!("page.html");
