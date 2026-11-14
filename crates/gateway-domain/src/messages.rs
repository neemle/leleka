//! The pure part of the Anthropic Messages adapter: the request as a Responses request, and the reply fields.
//! The route layers, the SSE adaptation and the HTTP errors stay in `leleka-control-plane`.

pub mod reply;
pub mod request;

pub use reply::{error_type, error_value, message, stop, tool, usage};
pub use request::{Block, CountRequest, Request};
