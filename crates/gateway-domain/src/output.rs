//! The canonical output of a model, as the Responses and Messages code reads it (STRA-338 S23).
//!
//! A model family turns the token ids it generates into [`OutputEvent`]s: reasoning, answer text and whole tool
//! calls. Everything after that (the stream loops, the response items, the history) consumes the events only and
//! never asks which family produced them. A family is an adapter behind the bytes of the decoders; the dispatch is an
//! enum, so nothing is a trait object per token.
//!
//! Two readings exist because the gateway publishes in two ways, and each has a decoder of its own type, so what one
//! offers cannot be asked of the other:
//!
//! * [`LiveDecoder`] (plan [`LivePlan`]): text and tool calls are published as they complete (no reasoning, no
//!   structured output). Every event of `push` and `finish` is final.
//! * [`AtEndDecoder`] (plan [`AtEndPlan`]): the answer is read once the generation ended (reasoning or structured
//!   output). `push` returns only [`OutputEvent::ReasoningDelta`] pieces to show; `finish` returns the events that
//!   make up the response.

mod at_end;
mod cut;
mod event;
mod fold;
mod harmony;
mod live;
mod reasoning_preview;
mod token_bytes;
mod utf8;

pub use at_end::{AtEndDecoder, AtEndPlan};
pub use cut::cut_reasoning_for_corpus;
pub use event::{GENERATION_ENDED, OutputError, OutputEvent};
pub use fold::output_items;
pub use harmony::HarmonyDecoder;
pub use live::{LiveDecoder, LivePlan};

#[cfg(test)]
mod tests;
