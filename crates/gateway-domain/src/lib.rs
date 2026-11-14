//! Pure domain of the HTTP/Responses gateway (`leleka-control-plane`), layer L2 of `architecture.json`.
//!
//! * `sampling`: the sampling extensions a client may send and their validation, `EngineTune`.
//! * `reasoning_budget`: the thinking budget driver (generic over the engine and the tokenizer).
//! * `codec`: the model family (`TextCodec`, `Family`) as the Responses code sees it.
//! * `chat_completions`: a Chat Completions request as a Responses request, and the chat reply fields.
//! * `responses`: the Responses request and its validation, the rendered prompt, output items, the response trace.
//! * `messages`: the Anthropic Messages request as a Responses request, and the Messages reply fields.
//! * `output`: the canonical `OutputEvent` of a model and the per-family decoders that produce it (S23).
//! * `json_order`: tool results and schemas in the order the client wrote them, or sorted where wanted.
//!
//! Nothing here starts a thread, opens a socket or reads the environment, so the gateway rules can be tested without
//! tokio, axum or an engine. The HTTP layer, the ports and their adapters stay in `leleka-control-plane`.

pub mod chat_completions;
pub mod codec;
pub mod json_order;
pub mod messages;
pub mod output;
pub mod reasoning_budget;
pub mod responses;
pub mod sampler_limit;
pub mod sampling;
mod think_marker;

pub use sampling::EngineTune;
