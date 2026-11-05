//! Conversation parking, resume and checkpoint policy of `--serve`, port of
//! the conversation block of `generate.cpp` (`park_current`, the resume choice
//! at the head of a request, `checkpoint_at`, the periodic prompt checkpoint
//! and the end-of-request live-state update).
//!
//! State kept between requests:
//!
//!  * `live`: the tokens (and picture identities) the session holds right
//!    now, so a request starting with exactly them continues without a copy;
//!  * `checks`: saved running-state points, each a prefix of `live`; they form
//!    a chain (a radix cache collapsed onto the one branch of history whose
//!    cells the session holds). Its root, the deepest point every request so
//!    far shared (the end of the system prompt in practice), is pinned and the
//!    rest rotate by least recent use ([`eviction_victim`]);
//!  * `cache`: whole parked conversations in host RAM (opt in, byte and slot
//!    budgeted, admitted against physical memory), for switching between
//!    independent conversations without re-reading either.
//!
//! The device is behind [`SessionEngine`], so the identical policy runs
//! against CUDA owners in production, against host memory in tests, and
//! against a synthetic engine in the differential test vs the C++ original.

use super::cache::{
    CheckpointKey, ConversationCache, ConversationCheckpoint, ConversationImageKey,
    ConversationKvReuse, SavedConversation,
};
use super::memory::memory_admit;
use super::model::{ConvError, ConvResult};
use super::retention::eviction_victim;
use super::snapshot::{ConversationView, RestoreOutcome};
use crate::backend::original_prompt::{PromptAction, PromptPath};

/// Everything the policy needs from the device side.
pub trait SessionEngine {
    fn snapshot_bytes(&mut self, view: &ConversationView<'_>) -> ConvResult<usize>;
    fn snapshot_capture_bytes(
        &mut self,
        reuse: &ConversationKvReuse,
        view: &ConversationView<'_>,
    ) -> ConvResult<usize>;
    /// Capture the live session. `reuse` is consumed, including on failure.
    fn snapshot_save(
        &mut self,
        view: &ConversationView<'_>,
        reuse: ConversationKvReuse,
        reused_bytes: &mut usize,
    ) -> ConvResult<SavedConversation>;
    /// Reject an unusable image before anything is overwritten.
    fn snapshot_validate(&mut self, image: &SavedConversation) -> ConvResult<()>;
    fn snapshot_restore(&mut self, image: &SavedConversation) -> RestoreOutcome;
    fn checkpoint_save(&mut self, c: &mut ConversationCheckpoint) -> ConvResult<()>;
    fn checkpoint_restore(&mut self, c: &ConversationCheckpoint) -> ConvResult<()>;
    /// `cudaDeviceSynchronize`.
    fn synchronize(&mut self) -> ConvResult<()>;
    /// `session_zero` plus stream synchronisation: a fresh sequence.
    fn zero_session(&mut self) -> ConvResult<()>;
    /// `mtp.kv_restore(resume)`: the drafter's ring may hold cells past
    /// `resume` from a longer turn; make it consistent with `resume`.
    fn restore_draft(&mut self, resume: usize) -> ConvResult<()>;
    /// Control-vector (steering) state the next request reads with.
    fn set_steering(&mut self, enabled: bool);
    /// Available host physical memory; `None` when unknown.
    fn available_memory(&mut self) -> Option<u64>;
}

/// Serving options (`--prompt-cache`, `--prompt-cache-every`,
/// `--conversation-cache-mib`, `--conversation-cache-slots`,
/// `--conversation-cache-min-free-mib`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConversationOptions {
    /// Checkpoint chain capacity; 0 turns every conversation feature off.
    pub prompt_cache: i64,
    /// Periodic prompt checkpoints, in tokens; 0 disables them.
    pub prompt_cache_every: i64,
    /// Host RAM for parked conversations; 0 disables parking.
    pub conversation_cache_bytes: usize,
    pub conversation_cache_slots: usize,
    /// Physical memory that must stay free after a snapshot is taken.
    pub conversation_cache_min_free_bytes: u64,
    /// Keep the restored K/V buffers so the next capture rewrites less
    /// (`STRATA_SNAPSHOT_FULL_CAPTURE` unset).
    pub incremental_capture: bool,
    /// `STRATA_CKPT_REREAD`: re-read a checkpoint's tokens instead of
    /// restoring it (a correctness check of the checkpoint).
    pub reread_checkpoints: bool,
}

/// How the request starts reading its prompt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RequestStart {
    /// Prompt tokens that are not read again.
    pub resume: usize,
    /// Resumed from the live session (no copy) rather than a checkpoint.
    pub from_live: bool,
    /// A parked conversation was restored: `(prompt tokens it matched, live)`.
    pub restored: Option<(usize, bool)>,
    /// `STRATA_CKPT_REREAD` only: read `[0, reread_to)` again.
    pub reread_to: Option<usize>,
    /// First token that is actually read.
    pub read_from: usize,
}

pub struct ConversationManager {
    options: ConversationOptions,
    live: Vec<i32>,
    live_imgs: Vec<ConversationImageKey>,
    live_ok: bool,
    checks: Vec<ConversationCheckpoint>,
    /// The checkpoints' LRU clock; creation and every use advance it.
    check_clock: u64,
    /// The steering state the live session and the checkpoints were read with.
    cvec_cached: bool,
    cache: ConversationCache<SavedConversation>,
    pp_next_check: i64,
    events: Vec<String>,
}

mod impl_default_for_conversationoptions;
#[allow(unused_imports)]
pub use impl_default_for_conversationoptions::images_below;
#[allow(unused_imports)]
pub use impl_default_for_conversationoptions::starts_with;
#[allow(unused_imports)]
use impl_default_for_conversationoptions::is_allocation;
mod impl_conversationmanager;
