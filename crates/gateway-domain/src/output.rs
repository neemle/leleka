//! The canonical output of a model, as the Responses and Messages code reads it (STRA-338 S23).
//!
//! A model family turns the token ids it generates into [`OutputEvent`]s: reasoning, answer text and whole tool
//! calls. Everything after that (the stream loops, the response items, the history) consumes the events only and
//! never asks which family produced them. A family is an adapter behind [`OutputDecoder`]; the dispatch is an enum,
//! so nothing is a trait object per token.
//!
//! Two readings exist because the gateway publishes in two ways:
//!
//! * [`LivePlan`]: text and tool calls are published as they complete (no reasoning, no structured output). Every
//!   event of `push` and `finish` is final.
//! * [`AtEndPlan`]: the answer is read once the generation ended (reasoning or structured output). `push` returns
//!   only [`OutputEvent::ReasoningDelta`] pieces to show; `finish` returns the events that make up the response.

mod at_end;
mod decoder;
mod event;
mod fold;
mod harmony;
mod live;
mod reasoning_split;
mod utf8;

pub use decoder::{AtEndPlan, LivePlan, OutputDecoder, ReadPlan};
pub use event::{OutputError, OutputEvent};
pub use fold::output_items;
pub use harmony::HarmonyDecoder;
pub use utf8::drain_utf8;

#[cfg(test)]
mod tests;
