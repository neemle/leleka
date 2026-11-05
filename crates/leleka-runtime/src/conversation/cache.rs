//! CPU-only ownership and matching policy for parked conversations, port of
//! `core/conversation_cache.hpp`. Token equality, image identity and
//! steering (control-vector) mode are all required for reuse.
//!
//! The cache is generic over the parked payload ([`ParkedConversation`]) so
//! the exact same policy serves host-memory snapshots ([`SavedConversation`],
//! the Original's design) and device-resident sessions (the Rust serving
//! actor). Byte accounting uses `capacity()` of the owned vectors, exactly as
//! the original does, so images must be built with exact capacities.

use super::buffer::ConversationBuffer;
use std::collections::VecDeque;
use std::mem::size_of;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ConversationImageKey {
    pub start: i64,
    pub hash: u64,
}

/// A saved point of the running state (GDN recurrence, PLE history, QSA
/// indexer tails) that a request resumes its prompt from.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ConversationCheckpoint {
    pub ids: Vec<i32>,
    pub imgs: Vec<ConversationImageKey>,
    pub gdn: Vec<u8>,
    pub ple: Vec<u8>,
    pub tails: Vec<u8>,
    pub dead: Vec<u8>,
    pub block_pos: Vec<u8>,
    /// Root-pinned/LRU retention stamp of the checkpoint chain.
    pub used: u64,
    /// Ordinary layer-split checkpoints retain each device's running state.
    /// Whole-session parking is single-GPU and rejects these parts.
    pub stage_parts: Vec<ConversationCheckpoint>,
}

/// Identity-layout K/V pages and completed indexer rows of one layer. For
/// streamed layers the source is the authoritative host pool, NOT the
/// replaceable VRAM slots.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ConversationKv {
    pub format: i32,
    pub cells: i64,
    pub heads: i64,
    pub head_dim: i64,
    pub page_size: i64,
    pub pooled_rows: i64,
    pub idx_dim: i64,
    pub k: ConversationBuffer,
    pub v: ConversationBuffer,
    pub k_scale: ConversationBuffer,
    pub v_scale: ConversationBuffer,
    pub pooled: ConversationBuffer,
}

/// K/V buffers kept from a restored image so the next capture only rewrites
/// what changed.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ConversationKvReuse {
    pub kv: Vec<ConversationKv>,
    /// Original image extent for validation, and the earliest subsequent rewrite.
    pub captured_tokens: i64,
    pub unchanged_tokens: i64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SavedConversation {
    /// Runtime compatibility only; NOT a model/weights identity or disk schema.
    pub geometry: [i64; 18],
    /// The layer carve the image was captured from; restore requires the same.
    pub layer_lo: i64,
    pub layer_hi: i64,
    pub live: ConversationCheckpoint,
    pub checkpoints: Vec<ConversationCheckpoint>,
    /// Main layers followed by the draft layer.
    pub kv: Vec<ConversationKv>,
    pub cvec: bool,
}

/// Token and image identity of one saved point.
#[derive(Clone, Copy, Debug)]
pub struct CheckpointKey<'a> {
    pub ids: &'a [i32],
    pub imgs: &'a [ConversationImageKey],
}

/// What the cache needs to know about a parked conversation.
pub trait ParkedConversation {
    fn live_ids(&self) -> &[i32];
    fn live_images(&self) -> &[ConversationImageKey];
    fn checkpoint_keys(&self) -> Vec<CheckpointKey<'_>>;
    /// Steering mode the state was read with; a mismatch is never reusable.
    fn cvec(&self) -> bool;
    /// Bytes charged against the cache budget.
    fn bytes(&self) -> usize;
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Match {
    pub index: usize,
    pub tokens: i64,
    pub live: bool,
}

#[derive(Debug)]
pub struct ConversationCache<E: ParkedConversation = SavedConversation> {
    budget: usize,
    slots: usize,
    bytes: usize,
    evictions: usize,
    superseded: usize,
    /// Least recently active first.
    entries: VecDeque<E>,
    reuse: ConversationKvReuse,
}

#[cfg(test)]
mod tests;

mod impl_conversationcheckpoint;
#[allow(unused_imports)]
pub use impl_conversationcheckpoint::prefix_len;
#[allow(unused_imports)]
pub use impl_conversationcheckpoint::conversation_prefix;
mod impl_conversationcache;
