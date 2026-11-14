//! Publication and rollback of a prompt chunk: `OriginalPromptPending::publish`, and the drops that close the
//! executor or abort an unpublished transaction. Also the `PromptRunner` that drives the chunks of a prompt plan, and
//! `driver_error`.

use super::{
    ChunkCaches, ChunkDraft, Error, NoPromptHooks, OriginalPromptComposer, OriginalPromptExecutor, OriginalPromptHooks,
    OriginalPromptPending, PromptChunkSource, PromptChunkTarget, PromptWeights, Result, Stage, TargetStepOrigin,
    TokenId,
};
use crate::qwen_forward::session::original_prompt::{DraftRollback, PromptPublication};

impl Drop for OriginalPromptExecutor<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
impl OriginalPromptPending<'_, '_, '_> {
    /// Any fallible publication leaves the owning transaction present so Drop
    /// restores both real physical accepted prefixes. Success consumes it.
    pub(in crate::qwen_forward) fn publish(mut self) -> Result<(TargetStepOrigin, Option<TokenId>)> {
        let weights = PromptWeights { binding: self.binding, dense: self.dense };
        let publication =
            PromptPublication { completed: &self.completed, draft_kv: &self.draft_kv, sample: &self.sample };
        let txn = self.txn.as_mut().ok_or(Error::IdentityMismatch)?;
        let result = txn.publish(weights, self.layers, publication, self.draft);
        if result.is_ok() {
            self.txn.take();
        }
        result
    }
}
impl Drop for OriginalPromptPending<'_, '_, '_> {
    fn drop(&mut self) {
        if let Some(txn) = self.txn.take() {
            let weights = PromptWeights { binding: self.binding, dense: self.dense };
            let rollback = DraftRollback { draft: self.draft, prior: &self.draft_checkpoint };
            if txn.abort_with_draft(weights, self.layers, &self.checkpoint, rollback).is_err() {
                *self.failed = true;
            }
        }
    }
}
impl OriginalPromptHooks for NoPromptHooks {}
impl<C: FnMut() -> bool, H: OriginalPromptHooks + ?Sized> crate::backend::original_prompt::PromptRunner
    for OriginalPromptComposer<'_, '_, '_, C, H>
{
    type Error = Error;
    fn cancelled(&mut self) -> bool {
        (self.cancel)()
    }
    fn batched(&mut self, action: &crate::backend::original_prompt::PromptAction) -> Result<()> {
        // `resume`/`reread_to` are scheduler operands, never certificates: the chronological session must already be
        // exactly at the chunk's first position.
        if self.session.target_origin()?.next_position() != action.first as u64 {
            return Err(Error::IdentityMismatch);
        }
        let target = PromptChunkTarget {
            weights: PromptWeights::new(self.binding, self.dense),
            session: &mut *self.session,
            tokens: PromptChunkSource { source: self.source, count: action.count },
        };
        let caches = ChunkCaches { kar: self.kar.as_deref_mut(), moe: &mut *self.moe, arena: &mut *self.arena };
        let draft = ChunkDraft { session: &mut *self.draft, embedding: self.embedding, policy: self.policy };
        let pending = self.executor.forward(target, caches, draft, &mut *self.cancel)?;
        self.last_published = Some(pending.publish()?);
        Ok(())
    }
    fn verify_window(&mut self, action: &crate::backend::original_prompt::PromptAction) -> Result<()> {
        self.hooks.verify_window(action.first, action.count)
    }
    fn final_seed(&mut self, action: &crate::backend::original_prompt::PromptAction) -> Result<()> {
        self.hooks.final_seed(action.first)
    }
    fn checkpoint(&mut self, end: usize) -> Result<()> {
        self.hooks.checkpoint(end)
    }
}
/// Runs `plan` to its final seed through `composer`. `admitted_capacity` is the capacity the executor, arena and cache
/// were built for. Cancellation maps to the same refusal `forward` returns when its draft recording is cancelled.
pub(in crate::qwen_forward) fn run_original_prompt<C: FnMut() -> bool, H: OriginalPromptHooks + ?Sized>(
    plan: crate::backend::original_prompt::PromptPlan<'_>,
    admitted_capacity: usize,
    composer: &mut OriginalPromptComposer<'_, '_, '_, C, H>,
) -> Result<crate::backend::original_prompt::DriveSummary> {
    use crate::backend::original_prompt::{DriveError, drive};
    drive(plan, admitted_capacity, composer).map_err(|e| match e {
        DriveError::Cancelled { .. } => Error::Unsupported(Stage::Session),
        DriveError::Contract(_) => Error::InvalidDimension,
        DriveError::Runner(e) => e,
    })
}
pub(super) fn driver_error(error: leleka_cuda_driver::Error) -> Error {
    if crate::driver_errors_traced() {
        eprintln!("driver error: {error:?}");
    }
    match error {
        leleka_cuda_driver::Error::NonFiniteMmqOutput(_) => Error::NonFinite,
        leleka_cuda_driver::Error::BudgetExceeded | leleka_cuda_driver::Error::HostAllocation => Error::InputAllocation,
        leleka_cuda_driver::Error::ContextMismatch => Error::IdentityMismatch,
        leleka_cuda_driver::Error::InvalidQwenShape | leleka_cuda_driver::Error::InvalidSize => Error::InvalidDimension,
        leleka_cuda_driver::Error::UnsupportedQwenOperation => Error::Unsupported(Stage::Session),
        _ => Error::CudaExecution,
    }
}
