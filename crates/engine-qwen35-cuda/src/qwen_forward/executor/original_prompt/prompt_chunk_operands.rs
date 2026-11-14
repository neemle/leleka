//! The operand groups one batched prompt chunk passes between the phases of `OriginalPromptExecutor::forward`.
use super::{
    KarPleCache, MoeWeightCache, OriginalDraftCheckpoint, OriginalDraftSession, OriginalMtpScalarPolicy,
    OriginalPrefillArena, OriginalPromptEmbedding, OriginalPromptInput, OriginalPromptTxn, OriginalSessionCheckpoint,
    PromptWeights, QwenSession, TokenId,
};

/// The next `count` tokens of the prompt source that one chunk consumes.
#[derive(Clone, Copy)]
pub(in crate::qwen_forward) struct PromptChunkSource<'a> {
    pub(in crate::qwen_forward) source: &'a std::rc::Rc<OriginalPromptInput>,
    pub(in crate::qwen_forward) count: usize,
}

/// What one chunk advances: the target model weights, the target session and the prompt tokens it consumes.
pub(in crate::qwen_forward) struct PromptChunkTarget<'session, 'program, 'ctx> {
    pub(in crate::qwen_forward) weights: PromptWeights<'program, 'ctx>,
    pub(in crate::qwen_forward) session: &'session mut QwenSession<'ctx>,
    pub(in crate::qwen_forward) tokens: PromptChunkSource<'program>,
}

/// The PLE cache, the expert cache and the device arena a chunk computes in.
pub(in crate::qwen_forward) struct ChunkCaches<'a, 'loan, 'ctx> {
    pub(in crate::qwen_forward) kar: Option<&'a mut KarPleCache<'ctx>>,
    pub(in crate::qwen_forward) moe: &'a mut MoeWeightCache<'ctx>,
    pub(in crate::qwen_forward) arena: &'a mut OriginalPrefillArena<'loan, 'ctx>,
}

/// The draft session of a chunk, the embedding its draft KV is computed from and the scalar draft policy.
pub(in crate::qwen_forward) struct ChunkDraft<'a, 'ctx> {
    pub(in crate::qwen_forward) session: &'a mut OriginalDraftSession<'ctx>,
    pub(in crate::qwen_forward) embedding: &'a OriginalPromptEmbedding<'ctx>,
    pub(in crate::qwen_forward) policy: &'a OriginalMtpScalarPolicy,
}

impl<'ctx> ChunkDraft<'_, 'ctx> {
    /// The same draft for a shorter borrow, so the draft session is usable again after the chunk.
    pub(in crate::qwen_forward) fn reborrow(&mut self) -> ChunkDraft<'_, 'ctx> {
        ChunkDraft { session: &mut *self.session, embedding: self.embedding, policy: self.policy }
    }
}

/// A chunk whose inputs are being staged: its weights, open prompt transaction and the window it consumes.
pub(super) struct ChunkInFlight<'a, 'txn, 'ctx> {
    pub(super) weights: PromptWeights<'a, 'ctx>,
    pub(super) txn: &'a mut OriginalPromptTxn<'txn, 'ctx>,
    pub(super) window: &'a [TokenId],
    pub(super) first_position: u64,
    pub(super) source: &'a std::rc::Rc<OriginalPromptInput>,
}

/// What every layer and the final row of a chunk work against: weights, expert cache and prompt transaction.
pub(super) struct ChunkWork<'a, 'txn, 'ctx> {
    pub(super) weights: PromptWeights<'a, 'ctx>,
    pub(super) moe: &'a mut MoeWeightCache<'ctx>,
    pub(super) txn: &'a OriginalPromptTxn<'txn, 'ctx>,
}

/// The still-open prompt transaction of a chunk and the expert cache whose prompt stream a failure must end.
pub(super) struct OpenChunk<'session, 'a, 'ctx> {
    pub(super) txn: OriginalPromptTxn<'session, 'ctx>,
    pub(super) moe: &'a mut MoeWeightCache<'ctx>,
}

/// The draft session and the two checkpoints a failed chunk is rolled back to.
pub(super) struct ChunkRollback<'program, 'ctx> {
    pub(super) draft: &'program mut OriginalDraftSession<'ctx>,
    pub(super) checkpoint: OriginalSessionCheckpoint<'ctx>,
    pub(super) draft_checkpoint: OriginalDraftCheckpoint,
}
